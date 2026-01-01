package main

import (
	"encoding/json"
	"flag"
	"log"
	"math/rand"
	"net/http"
	"os"
	"runtime"
	"sync"
	"time"

	"github.com/notnil/chess"
	ort "github.com/yalue/onnxruntime_go"
)

type ONNXEvalInterface interface {
	Eval(fen string) (float32, map[string]float32, error)
}

type ONNXBatchedEvaluator struct {
	Evaluator ONNXEvalInterface
	Cache     sync.Map
}

func NewONNXBatchedEvaluator(eval ONNXEvalInterface) *ONNXBatchedEvaluator {
	return &ONNXBatchedEvaluator{
		Evaluator: eval,
	}
}

// Evaluate implements the Evaluator interface from engine.go
func (e *ONNXBatchedEvaluator) Evaluate(game *chess.Game) NNResult {
	fen := game.Position().String()
	if v, ok := e.Cache.Load(fen); ok {
		return v.(NNResult)
	}

	val, policy, err := e.Evaluator.Eval(fen)
	if err != nil {
		return NNResult{Value: 0, Policy: make(map[string]float32)}
	}

	// Centering value: model 0..1 -> MCTS -1..1 to match engine.go logic
	res := NNResult{
		Value:  (val * 2) - 1,
		Policy: policy,
	}
	e.Cache.Store(fen, res)
	return res
}

// --- HTTP request/response ---
type MoveRequest struct {
	FEN string `json:"fen"`
}

type MoveResponse struct {
	Move string `json:"move"`
}

// --- CORS wrapper ---
func withCORS(h http.HandlerFunc) http.HandlerFunc {
	return func(w http.ResponseWriter, r *http.Request) {
		log.Printf("[HTTP] %s %s from %s\n", r.Method, r.URL.Path, r.RemoteAddr)

		w.Header().Set("Access-Control-Allow-Origin", "*")
		w.Header().Set("Access-Control-Allow-Methods", "GET, POST, OPTIONS")
		w.Header().Set("Access-Control-Allow-Headers", "Content-Type")

		if r.Method == http.MethodOptions {
			w.WriteHeader(http.StatusOK)
			return
		}
		h(w, r)
	}
}

// --- Move handler ---
func moveHandler(engine *Engine) http.HandlerFunc {
	return func(w http.ResponseWriter, r *http.Request) {
		log.Println("[HTTP] Move request received")

		var req MoveRequest
		if err := json.NewDecoder(r.Body).Decode(&req); err != nil {
			log.Println("[HTTP] Invalid JSON body:", err)
			http.Error(w, "Invalid JSON", http.StatusBadRequest)
			return
		}

		log.Printf("[HTTP] FEN received: %s\n", req.FEN)

		if req.FEN == "" {
			log.Println("[HTTP] Empty FEN received")
			http.Error(w, "Empty FEN", http.StatusBadRequest)
			return
		}

		pos, err := chess.FEN(req.FEN)
		if err != nil {
			log.Println("[HTTP] Invalid FEN:", req.FEN)
			http.Error(w, "Invalid FEN", http.StatusBadRequest)
			return
		}

		log.Println("[HTTP] Creating game and computing move...")
		game := chess.NewGame(pos)

		// Add panic recovery
		defer func() {
			if r := recover(); r != nil {
				log.Printf("[HTTP] PANIC: %v\n", r)
				http.Error(w, "Internal server error", http.StatusInternalServerError)
			}
		}()

		move := engine.BestMove(game)
		log.Printf("[HTTP] Move computed: %s\n", move.String())

		json.NewEncoder(w).Encode(MoveResponse{Move: move.String()})
		log.Println("[HTTP] Response sent")
	}
}

// detectLibraryPath tries to find the ONNX runtime library
func detectLibraryPath() string {
	// Check common locations based on OS
	var candidates []string

	switch runtime.GOOS {
	case "windows":
		candidates = []string{
			"onnxruntime.dll",
			"./onnxruntime.dll",
			"C:/Program Files/onnxruntime/lib/onnxruntime.dll",
		}
	case "darwin":
		candidates = []string{
			"libonnxruntime.dylib",
			"./libonnxruntime.dylib",
			"/usr/local/lib/libonnxruntime.dylib",
		}
	default: // linux
		candidates = []string{
			"libonnxruntime.so",
			"./libonnxruntime.so",
			"/usr/local/lib/libonnxruntime.so",
			"/usr/lib/libonnxruntime.so",
		}
	}

	// Check if any candidate exists
	for _, path := range candidates {
		if _, err := os.Stat(path); err == nil {
			return path
		}
	}

	return candidates[0] // Return default if none found
}

func main() {
	rand.Seed(time.Now().UnixNano())

	// --- Command line flags ---
	modelPath := flag.String("model", "", "Path to ONNX model file")
	libPath := flag.String("lib", "", "Path to ONNX runtime library (auto-detected if not specified)")
	port := flag.String("port", "9000", "HTTP port to listen on")
	useHTTP := flag.Bool("http", false, "Force HTTP-based evaluation instead of ONNX")
	flag.Parse()

	var engine *Engine

	// --- Setup ONNX or HTTP evaluator ---
	if *modelPath != "" && !*useHTTP {
		// Set ONNX runtime library path
		libraryPath := *libPath
		if libraryPath == "" {
			libraryPath = detectLibraryPath()
		}

		log.Printf("Using ONNX runtime library: %s\n", libraryPath)
		ort.SetSharedLibraryPath(libraryPath)

		// Load ONNX model
		log.Printf("Loading ONNX model from: %s\n", *modelPath)
		onnxEval, err := NewONNXEvaluator(*modelPath)
		if err != nil {
			log.Fatalf("Failed to load ONNX model: %v", err)
		}
		// onnxEval.Destroy() should likely be called on exit or through the interface
		// defer onnxEval.Destroy() 

		// Create ONNX-based batched evaluator
		eval := NewONNXBatchedEvaluator(onnxEval)
		engine = NewEngine(eval)

		log.Println("✓ ONNX model loaded successfully")
		log.Println("✓ Engine ready with local ONNX evaluation")
	} else {
		// Use HTTP-based evaluation
		if *modelPath == "" {
			log.Println("No model specified, using HTTP-based neural network evaluator")
		} else {
			log.Println("HTTP mode forced, using HTTP-based neural network evaluator")
		}
		log.Println("⚠ Make sure your Python NN server is running on http://localhost:8000")

		eval := NewBatchedEvaluator()
		engine = NewEngine(eval)
	}

	// --- HTTP endpoint ---
	http.HandleFunc("/move", withCORS(moveHandler(engine)))
	// StockfishMoveHandler must be defined in another file or same package
	http.HandleFunc("/stockfish-move", withCORS(StockfishMoveHandler()))

	log.Printf("🚀 Go MCTS chess engine listening on :%s\n", *port)
	log.Fatal(http.ListenAndServe(":"+*port, nil))
}