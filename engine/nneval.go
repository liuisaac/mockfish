// nneval.go
package main

import (
	"fmt"
	"log"
	"math"
	"path/filepath"
	"sort"
	"sync"

	"github.com/notnil/chess"
	ort "github.com/yalue/onnxruntime_go"
)

// ============================================================
// Config
// ============================================================

const (
	TopKMoves = 10  // Increased from 3 to get more moves
)

// ============================================================
// Tensor / input utilities
// ============================================================

// boolToFloat converts a bool to float32
func boolToFloat(b bool) float32 {
	if b {
		return 1.0
	}
	return 0.0
}

// fenToInput converts a FEN string to a float32 input tensor representation
func fenToInput(fen string) ([]float32, error) {
	game := chess.NewGame()
	if err := game.Position().UnmarshalText([]byte(fen)); err != nil {
		return nil, fmt.Errorf("invalid FEN: %v", err)
	}
	pos := game.Position()

	data := make([]float32, 64*18)
	flip := pos.Turn() == chess.Black

	channelMap := map[chess.PieceType]int{
		chess.Pawn:   0,
		chess.Knight: 1,
		chess.Bishop: 2,
		chess.Rook:   3,
		chess.Queen:  4,
		chess.King:   5,
	}

	for sq := chess.Square(0); sq < 64; sq++ {
		modelSq := int(sq)
		if flip {
			modelSq ^= 56
		}

		piece := pos.Board().Piece(sq)
		if piece.Type() != chess.NoPieceType {
			ch := channelMap[piece.Type()]
			if piece.Color() == chess.Black {
				ch += 6
			}
			data[int(sq)*18+ch] = 1.0
		}

		data[int(sq)*18+12] = boolToFloat(pos.Turn() == chess.White)

		// Castling rights
		cr := pos.CastleRights()
		data[int(sq)*18+13] = boolToFloat(cr.CanCastle(chess.White, chess.KingSide))
		data[int(sq)*18+14] = boolToFloat(cr.CanCastle(chess.White, chess.QueenSide))
		data[int(sq)*18+15] = boolToFloat(cr.CanCastle(chess.Black, chess.KingSide))
		data[int(sq)*18+16] = boolToFloat(cr.CanCastle(chess.Black, chess.QueenSide))

		mvNum := float32(pos.HalfMoveClock())
		data[int(sq)*18+17] = float32(math.Min(float64(mvNum/100.0), 1.0))
	}

	return data, nil
}

// softmax computes softmax over a slice
func softmax(xs []float32) []float32 {
	out := make([]float32, len(xs))
	maxv := float32(-math.MaxFloat32)
	for _, v := range xs {
		if v > maxv {
			maxv = v
		}
	}
	var sum float32
	for i, v := range xs {
		e := float32(math.Exp(float64(v - maxv)))
		out[i] = e
		sum += e
	}
	for i := range out {
		out[i] /= sum
	}
	return out
}

// moveScore holds move and corresponding score
type moveScore struct {
	move  string
	score float32
}

// pickTopK selects top K moves from raw logits
func pickTopK(fen string, raw []float32, k int) map[string]float32 {
	game := chess.NewGame()
	_ = game.Position().UnmarshalText([]byte(fen))
	flip := game.Position().Turn() == chess.Black

	var scored []moveScore
	for _, m := range game.ValidMoves() {
		from := int(m.S1())
		to := int(m.S2())
		if flip {
			from ^= 56
			to ^= 56
		}
		idx := from*64 + to
		if idx < len(raw) {
			scored = append(scored, moveScore{move: m.String(), score: raw[idx]})
		}
	}
	
	if len(scored) == 0 {
		// Fallback: return uniform distribution
		out := make(map[string]float32)
		p := float32(1.0) / float32(len(game.ValidMoves()))
		for _, m := range game.ValidMoves() {
			out[m.String()] = p
		}
		return out
	}
	
	sort.Slice(scored, func(i, j int) bool {
		return scored[i].score > scored[j].score
	})

	out := make(map[string]float32)
	for i := 0; i < k && i < len(scored); i++ {
		out[scored[i].move] = scored[i].score
	}
	return out
}

// ============================================================
// ONNXEvaluator
// ============================================================

type ONNXEvaluator struct {
	inputNames       []string
	outputNames      []string
	inputShape       ort.Shape
	wdlOutputShape   ort.Shape
	moveOutputShape  ort.Shape
	session          *ort.AdvancedSession
	inputTensor      *ort.Tensor[float32]
	wdlOutputTensor  *ort.Tensor[float32]
	moveOutputTensor *ort.Tensor[float32]
	mu               sync.Mutex
}

func NewONNXEvaluator(modelFile string) (*ONNXEvaluator, error) {
	if err := ort.InitializeEnvironment(); err != nil {
		return nil, fmt.Errorf("failed to initialize ONNX: %v", err)
	}

	absPath := modelFile
	if !filepath.IsAbs(modelFile) {
		var err error
		absPath, err = filepath.Abs(modelFile)
		if err != nil {
			return nil, err
		}
	}

	inputShape := ort.NewShape(1, 64, 18)
	wdlOutputShape := ort.NewShape(1, 3)
	moveOutputShape := ort.NewShape(1, 4096)

	// Create tensors that will be reused
	inputTensor, err := ort.NewEmptyTensor[float32](inputShape)
	if err != nil {
		return nil, err
	}

	wdlOutputTensor, err := ort.NewEmptyTensor[float32](wdlOutputShape)
	if err != nil {
		inputTensor.Destroy()
		return nil, err
	}

	moveOutputTensor, err := ort.NewEmptyTensor[float32](moveOutputShape)
	if err != nil {
		inputTensor.Destroy()
		wdlOutputTensor.Destroy()
		return nil, err
	}

	// Create session with these tensors
	session, err := ort.NewAdvancedSession(
		absPath,
		[]string{"board"},
		[]string{"wdl_logits", "move_logits"},
		[]ort.ArbitraryTensor{inputTensor},
		[]ort.ArbitraryTensor{wdlOutputTensor, moveOutputTensor},
		nil,
	)
	if err != nil {
		inputTensor.Destroy()
		wdlOutputTensor.Destroy()
		moveOutputTensor.Destroy()
		return nil, fmt.Errorf("failed to create session: %v", err)
	}

	log.Printf("[ONNX] Model loaded successfully from %s\n", modelFile)

	return &ONNXEvaluator{
		inputNames:       []string{"board"},
		outputNames:      []string{"wdl_logits", "move_logits"},
		inputShape:       inputShape,
		wdlOutputShape:   wdlOutputShape,
		moveOutputShape:  moveOutputShape,
		session:          session,
		inputTensor:      inputTensor,
		wdlOutputTensor:  wdlOutputTensor,
		moveOutputTensor: moveOutputTensor,
	}, nil
}

func (e *ONNXEvaluator) Eval(fen string) (float32, map[string]float32, error) {
	e.mu.Lock()
	defer e.mu.Unlock()

	// Convert FEN to input data
	inputData, err := fenToInput(fen)
	if err != nil {
		return 0, nil, err
	}

	// Copy input data into the tensor
	copy(e.inputTensor.GetData(), inputData)

	// Run inference
	err = e.session.Run()
	if err != nil {
		return 0, nil, fmt.Errorf("inference failed: %v", err)
	}

	// Get WDL results
	wdlData := e.wdlOutputTensor.GetData()
	if len(wdlData) < 3 {
		return 0, nil, fmt.Errorf("invalid WDL output size: %d", len(wdlData))
	}

	wdlProbs := softmax(wdlData[:3])
	value := -wdlProbs[0] + wdlProbs[2]

	// Get move policy results
	moveData := e.moveOutputTensor.GetData()
	if len(moveData) < 4096 {
		return 0, nil, fmt.Errorf("invalid move output size: %d", len(moveData))
	}

	// Apply softmax to move logits first
	moveSoftmax := softmax(moveData)
	
	// Convert move logits to policy for valid moves
	policy := pickTopK(fen, moveSoftmax, TopKMoves)
	
	// Normalize policy to sum to 1.0
	var sum float32
	for _, p := range policy {
		sum += p
	}
	if sum > 0 {
		for move := range policy {
			policy[move] /= sum
		}
	} else {
		// Fallback to uniform if no valid moves found
		game := chess.NewGame()
		_ = game.Position().UnmarshalText([]byte(fen))
		moves := game.ValidMoves()
		if len(moves) > 0 {
			p := float32(1.0) / float32(len(moves))
			for _, m := range moves {
				policy[m.String()] = p
			}
		}
	}

	return value, policy, nil
}

func (e *ONNXEvaluator) Destroy() {
	if e.inputTensor != nil {
		e.inputTensor.Destroy()
	}
	if e.wdlOutputTensor != nil {
		e.wdlOutputTensor.Destroy()
	}
	if e.moveOutputTensor != nil {
		e.moveOutputTensor.Destroy()
	}
	if e.session != nil {
		e.session.Destroy()
	}
	ort.DestroyEnvironment()
}