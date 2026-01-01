package main

import (
	"bufio"
	"encoding/json"
	"fmt"
	"log"
	"net/http"
	"os"
	"os/exec"
	"path/filepath"
	"runtime"
	"strings"
	"sync"
	"time"

	"github.com/notnil/chess"
)

// StockfishEngine manages a Stockfish process
type StockfishEngine struct {
	cmd    *exec.Cmd
	stdin  *bufio.Writer
	stdout *bufio.Reader
	mu     sync.Mutex
}

var (
	stockfishInstance *StockfishEngine
	stockfishError    error
	stockfishOnce     sync.Once
)

// GetStockfishEngine returns a singleton Stockfish instance
func GetStockfishEngine() (*StockfishEngine, error) {
	stockfishOnce.Do(func() {
		stockfishInstance, stockfishError = NewStockfishEngine()
	})
	return stockfishInstance, stockfishError
}

// NewStockfishEngine creates a new Stockfish engine instance
func NewStockfishEngine() (*StockfishEngine, error) {
	// Get current working directory
	cwd, _ := os.Getwd()
	log.Printf("[STOCKFISH] Current working directory: %s", cwd)
	
	// Try multiple paths for Stockfish
	var stockfishPaths []string
	
	if runtime.GOOS == "windows" {
		stockfishPaths = []string{
			"stockfish.exe",                        // In PATH
			filepath.Join(cwd, "stockfish.exe"),    // In current directory
			".\\stockfish.exe",                     // Relative
			"engine\\stockfish.exe",                // In engine subdirectory
		}
	} else {
		stockfishPaths = []string{
			"stockfish",
			filepath.Join(cwd, "stockfish"),
			"./stockfish",
			"engine/stockfish",
			"/usr/local/bin/stockfish",
			"/usr/bin/stockfish",
		}
	}

	var foundPath string
	
	// Try each path
	log.Printf("[STOCKFISH] Searching for Stockfish executable...")
	for _, path := range stockfishPaths {
		log.Printf("[STOCKFISH] Trying: %s", path)
		
		// Check if file exists
		if _, err := os.Stat(path); err == nil {
			log.Printf("[STOCKFISH] File exists, testing execution...")
			// Try to execute it
			testCmd := exec.Command(path)
			if err := testCmd.Start(); err == nil {
				testCmd.Process.Kill()
				testCmd.Wait()
				foundPath = path
				log.Printf("[STOCKFISH] ✓ Found working Stockfish at: %s", path)
				break
			} else {
				log.Printf("[STOCKFISH] File exists but cannot execute: %v", err)
			}
		}
	}

	if foundPath == "" {
		return nil, fmt.Errorf("stockfish.exe not found. Current directory: %s. Please ensure stockfish.exe is in the same directory as your executable", cwd)
	}
	
	cmd := exec.Command(foundPath)
	
	stdin, err := cmd.StdinPipe()
	if err != nil {
		return nil, fmt.Errorf("failed to get stdin pipe: %v", err)
	}

	stdout, err := cmd.StdoutPipe()
	if err != nil {
		return nil, fmt.Errorf("failed to get stdout pipe: %v", err)
	}

	if err := cmd.Start(); err != nil {
		return nil, fmt.Errorf("failed to start Stockfish from %s: %v", foundPath, err)
	}

	engine := &StockfishEngine{
		cmd:    cmd,
		stdin:  bufio.NewWriter(stdin),
		stdout: bufio.NewReader(stdout),
	}

	// Initialize UCI protocol
	if err := engine.sendCommand("uci"); err != nil {
		return nil, err
	}

	// Wait for uciok
	for {
		line, err := engine.readLine()
		if err != nil {
			return nil, err
		}
		if line == "uciok" {
			break
		}
	}

	// Set to UCI mode
	if err := engine.sendCommand("isready"); err != nil {
		return nil, err
	}

	// Wait for readyok
	for {
		line, err := engine.readLine()
		if err != nil {
			return nil, err
		}
		if line == "readyok" {
			break
		}
	}

	log.Printf("✓ Stockfish engine initialized from: %s\n", foundPath)
	return engine, nil
}

// sendCommand sends a command to Stockfish
func (e *StockfishEngine) sendCommand(cmd string) error {
	if _, err := e.stdin.WriteString(cmd + "\n"); err != nil {
		return err
	}
	return e.stdin.Flush()
}

// readLine reads a line from Stockfish output
func (e *StockfishEngine) readLine() (string, error) {
	line, err := e.stdout.ReadString('\n')
	if err != nil {
		return "", err
	}
	return strings.TrimSpace(line), nil
}

// GetBestMove gets the best move for a given FEN position
func (e *StockfishEngine) GetBestMove(fen string, depth int, moveTime int) (string, error) {
	e.mu.Lock()
	defer e.mu.Unlock()

	// Set position
	if err := e.sendCommand(fmt.Sprintf("position fen %s", fen)); err != nil {
		return "", err
	}

	// Start search
	var searchCmd string
	if moveTime > 0 {
		searchCmd = fmt.Sprintf("go movetime %d", moveTime)
	} else if depth > 0 {
		searchCmd = fmt.Sprintf("go depth %d", depth)
	} else {
		searchCmd = "go movetime 1000" // Default 1 second
	}

	if err := e.sendCommand(searchCmd); err != nil {
		return "", err
	}

	// Read until we get bestmove
	var bestMove string
	for {
		line, err := e.readLine()
		if err != nil {
			return "", err
		}

		if strings.HasPrefix(line, "bestmove") {
			parts := strings.Fields(line)
			if len(parts) >= 2 {
				bestMove = parts[1]
			}
			break
		}
	}

	if bestMove == "" {
		return "", fmt.Errorf("no move returned from Stockfish")
	}

	return bestMove, nil
}

// Close shuts down the Stockfish engine
func (e *StockfishEngine) Close() error {
	e.mu.Lock()
	defer e.mu.Unlock()

	if err := e.sendCommand("quit"); err != nil {
		return err
	}

	return e.cmd.Wait()
}

// StockfishMoveRequest represents the request for a Stockfish move
type StockfishMoveRequest struct {
	FEN      string `json:"fen"`
	Depth    int    `json:"depth,omitempty"`    // Search depth (optional)
	MoveTime int    `json:"moveTime,omitempty"` // Time in milliseconds (optional)
}

// StockfishMoveResponse represents the response with Stockfish's move
type StockfishMoveResponse struct {
	Move  string `json:"move"`
	Error string `json:"error,omitempty"`
}

// StockfishMoveHandler handles requests for Stockfish moves
func StockfishMoveHandler() http.HandlerFunc {
	return func(w http.ResponseWriter, r *http.Request) {
		w.Header().Set("Content-Type", "application/json")
		
		var req StockfishMoveRequest
		if err := json.NewDecoder(r.Body).Decode(&req); err != nil {
			log.Println("[STOCKFISH] Invalid JSON body:", err)
			json.NewEncoder(w).Encode(StockfishMoveResponse{
				Error: "Invalid JSON",
			})
			return
		}

		if req.FEN == "" {
			log.Println("[STOCKFISH] Empty FEN received")
			json.NewEncoder(w).Encode(StockfishMoveResponse{
				Error: "Empty FEN",
			})
			return
		}

		// Validate FEN
		if _, err := chess.FEN(req.FEN); err != nil {
			log.Println("[STOCKFISH] Invalid FEN:", req.FEN)
			json.NewEncoder(w).Encode(StockfishMoveResponse{
				Error: "Invalid FEN",
			})
			return
		}

		// Get or create Stockfish engine
		engine, err := GetStockfishEngine()
		if err != nil {
			log.Println("[STOCKFISH] Stockfish not available:", err)
			json.NewEncoder(w).Encode(StockfishMoveResponse{
				Error: "Stockfish is not available. Please install Stockfish and ensure it's in your PATH or project directory.",
			})
			return
		}

		// Set defaults if not provided
		depth := req.Depth
		moveTime := req.MoveTime
		if depth == 0 && moveTime == 0 {
			moveTime = 1000 // Default 1 second
		}

		// Get best move
		start := time.Now()
		bestMove, err := engine.GetBestMove(req.FEN, depth, moveTime)
		if err != nil {
			log.Println("[STOCKFISH] Error getting move:", err)
			json.NewEncoder(w).Encode(StockfishMoveResponse{
				Error: fmt.Sprintf("Failed to get move: %v", err),
			})
			return
		}

		elapsed := time.Since(start)
		log.Printf("[STOCKFISH] Move: %s (%.3fs)\n", bestMove, elapsed.Seconds())

		json.NewEncoder(w).Encode(StockfishMoveResponse{
			Move: bestMove,
		})
	}
}