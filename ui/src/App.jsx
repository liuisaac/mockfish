import React, { useState, useEffect, useRef, useCallback } from 'react';
import { Chessground } from 'chessground';
import { Chess } from 'chess.js';

// Required Styles
import 'chessground/assets/chessground.base.css';
import 'chessground/assets/chessground.brown.css';
import 'chessground/assets/chessground.cburnett.css';

const ChessGame = () => {
  const game = useRef(new Chess());
  const boardRef = useRef(null);
  const groundRef = useRef(null);
  
  const [isThinking, setIsThinking] = useState(false);
  const [isAutoplay, setIsAutoplay] = useState(false);
  const [fen, setFen] = useState(game.current.fen());
  const [moveHistory, setMoveHistory] = useState([]);
  const [currentMoveIndex, setCurrentMoveIndex] = useState(-1);

  const updateBoard = useCallback(() => {
    const currentFen = game.current.fen();
    setFen(currentFen);

    if (groundRef.current) {
      groundRef.current.set({
        fen: currentFen,
        turnColor: game.current.turn() === 'w' ? 'white' : 'black',
        movable: {
          color: game.current.turn() === 'w' ? 'white' : 'black',
          dests: getDests()
        }
      });
    }
  }, []);

  const getDests = () => {
    const dests = new Map();
    game.current.moves({ verbose: true }).forEach(m => {
      if (!dests.has(m.from)) dests.set(m.from, []);
      dests.get(m.from).push(m.to);
    });
    return dests;
  };

  const addMoveToHistory = (move) => {
    const moveNumber = Math.floor(moveHistory.length / 2) + 1;
    const isWhite = moveHistory.length % 2 === 0;
    setMoveHistory(prev => [...prev, { 
      san: move.san, 
      fen: game.current.fen(),
      moveNumber,
      isWhite 
    }]);
    setCurrentMoveIndex(moveHistory.length);
  };

  const goToMove = (index) => {
    if (index < 0) {
      game.current = new Chess();
      setCurrentMoveIndex(-1);
    } else {
      const targetMove = moveHistory[index];
      game.current = new Chess(targetMove.fen);
      setCurrentMoveIndex(index);
    }
    updateBoard();
  };

  const fetchAiMove = async () => {
    if (game.current.isGameOver()) {
      setIsAutoplay(false);
      return;
    }

    // Only allow AI moves if we're at the latest position
    if (currentMoveIndex !== moveHistory.length - 1 && moveHistory.length > 0) {
      return;
    }

    setIsThinking(true);
    try {
      const isWhite = game.current.turn() === 'w';
      // Remove '9000/' from the strings
      const endpoint = isWhite ? "move" : "stockfish-move";

      // Keep the port 9000 in the base URL
      const response = await fetch(`http://localhost:9000/${endpoint}`, {
        method: 'POST',
        headers: { 'Content-Type': 'application/json' },
        body: JSON.stringify({ fen: game.current.fen() })
      });

      const data = await response.json();

      if (data.move) {
        const move = game.current.move(data.move);
        if (move) {
          addMoveToHistory(move);
          updateBoard();
        }
      }
    } catch (error) {
      console.error("AI Error:", error);
      setIsAutoplay(false);
    } finally {
      setIsThinking(false);
    }
  };

  useEffect(() => {
    let timeout;
    if (isAutoplay && !isThinking && !game.current.isGameOver() && currentMoveIndex === moveHistory.length - 1) {
      timeout = setTimeout(fetchAiMove, 500);
    }
    return () => clearTimeout(timeout);
  }, [isAutoplay, isThinking, fen, currentMoveIndex, moveHistory.length]);

  useEffect(() => {
    groundRef.current = Chessground(boardRef.current, {
      fen: game.current.fen(),
      movable: {
        free: false,
        dests: getDests(),
        events: {
          after: (orig, dest) => {
            if (currentMoveIndex !== moveHistory.length - 1 && moveHistory.length > 0) {
              // Don't allow manual moves when reviewing history
              groundRef.current.set({ fen: game.current.fen() });
              return;
            }
            const move = game.current.move({ from: orig, to: dest, promotion: 'q' });
            if (move) {
              addMoveToHistory(move);
              updateBoard();
              if (!isAutoplay) fetchAiMove();
            }
          }
        }
      }
    });
    return () => groundRef.current.destroy();
  }, []);

  const resetGame = () => {
    game.current = new Chess();
    setMoveHistory([]);
    setCurrentMoveIndex(-1);
    setIsAutoplay(false);
    updateBoard();
  };

  const formatMove = (move, index) => {
    if (move.isWhite) {
      return `${move.moveNumber}. ${move.san}`;
    }
    return move.san;
  };

  return (
    <div style={{ display: 'flex', gap: '20px', padding: '20px', fontFamily: 'Arial, sans-serif' }}>
      {/* Left: Board */}
      <div style={{ display: 'flex', flexDirection: 'column', alignItems: 'center', gap: '20px' }}>
        <div ref={boardRef} style={{ width: '512px', height: '512px' }} />
        <div style={{ display: 'flex', gap: '10px' }}>
          <button 
            onClick={() => setIsAutoplay(!isAutoplay)}
            disabled={currentMoveIndex !== moveHistory.length - 1 && moveHistory.length > 0}
            style={{ 
              padding: '10px 20px', 
              background: isAutoplay ? '#dc2626' : '#16a34a', 
              color: 'white',
              border: 'none',
              borderRadius: '4px',
              cursor: 'pointer',
              opacity: (currentMoveIndex !== moveHistory.length - 1 && moveHistory.length > 0) ? 0.5 : 1
            }}
          >
            {isAutoplay ? "Stop Fight" : "Start Bot vs Stockfish"}
          </button>
          <button 
            onClick={resetGame}
            style={{ 
              padding: '10px 20px', 
              background: '#6b7280', 
              color: 'white',
              border: 'none',
              borderRadius: '4px',
              cursor: 'pointer'
            }}
          >
            Reset
          </button>
        </div>
        <p style={{ margin: 0, fontWeight: 'bold' }}>
          {isThinking ? "Thinking..." : `Turn: ${game.current.turn() === 'w' ? 'Bot (White)' : 'Stockfish (Black)'}`}
        </p>
      </div>

      {/* Right: Move History */}
      <div style={{ 
        width: '300px', 
        border: '2px solid #d1d5db', 
        borderRadius: '8px',
        padding: '16px',
        background: '#f9fafb'
      }}>
        <h3 style={{ margin: '0 0 16px 0', borderBottom: '2px solid #d1d5db', paddingBottom: '8px' }}>
          Move History
        </h3>
        
        <div style={{ 
          display: 'flex', 
          gap: '8px', 
          marginBottom: '16px',
          justifyContent: 'space-between'
        }}>
          <button 
            onClick={() => goToMove(-1)}
            disabled={currentMoveIndex < 0}
            style={{
              padding: '6px 12px',
              background: currentMoveIndex < 0 ? '#e5e7eb' : '#3b82f6',
              color: currentMoveIndex < 0 ? '#9ca3af' : 'white',
              border: 'none',
              borderRadius: '4px',
              cursor: currentMoveIndex < 0 ? 'not-allowed' : 'pointer'
            }}
          >
            ⏮ Start
          </button>
          <button 
            onClick={() => goToMove(currentMoveIndex - 1)}
            disabled={currentMoveIndex < 0}
            style={{
              padding: '6px 12px',
              background: currentMoveIndex < 0 ? '#e5e7eb' : '#3b82f6',
              color: currentMoveIndex < 0 ? '#9ca3af' : 'white',
              border: 'none',
              borderRadius: '4px',
              cursor: currentMoveIndex < 0 ? 'not-allowed' : 'pointer'
            }}
          >
            ◀ Prev
          </button>
          <button 
            onClick={() => goToMove(currentMoveIndex + 1)}
            disabled={currentMoveIndex >= moveHistory.length - 1}
            style={{
              padding: '6px 12px',
              background: currentMoveIndex >= moveHistory.length - 1 ? '#e5e7eb' : '#3b82f6',
              color: currentMoveIndex >= moveHistory.length - 1 ? '#9ca3af' : 'white',
              border: 'none',
              borderRadius: '4px',
              cursor: currentMoveIndex >= moveHistory.length - 1 ? 'not-allowed' : 'pointer'
            }}
          >
            Next ▶
          </button>
          <button 
            onClick={() => goToMove(moveHistory.length - 1)}
            disabled={currentMoveIndex >= moveHistory.length - 1}
            style={{
              padding: '6px 12px',
              background: currentMoveIndex >= moveHistory.length - 1 ? '#e5e7eb' : '#3b82f6',
              color: currentMoveIndex >= moveHistory.length - 1 ? '#9ca3af' : 'white',
              border: 'none',
              borderRadius: '4px',
              cursor: currentMoveIndex >= moveHistory.length - 1 ? 'not-allowed' : 'pointer'
            }}
          >
            End ⏭
          </button>
        </div>

        <div style={{ 
          maxHeight: '500px', 
          overflowY: 'auto',
          background: 'white',
          border: '1px solid #e5e7eb',
          borderRadius: '4px',
          padding: '8px'
        }}>
          {moveHistory.length === 0 ? (
            <p style={{ color: '#9ca3af', textAlign: 'center', margin: '20px 0' }}>
              No moves yet
            </p>
          ) : (
            <div style={{ display: 'flex', flexWrap: 'wrap', gap: '4px' }}>
              {moveHistory.map((move, index) => (
                <div
                  key={index}
                  onClick={() => goToMove(index)}
                  style={{
                    padding: '4px 8px',
                    cursor: 'pointer',
                    background: index === currentMoveIndex ? '#dbeafe' : 'transparent',
                    borderRadius: '4px',
                    fontWeight: index === currentMoveIndex ? 'bold' : 'normal',
                    minWidth: move.isWhite ? '80px' : '60px',
                    border: index === currentMoveIndex ? '2px solid #3b82f6' : '1px solid transparent'
                  }}
                >
                  {formatMove(move, index)}
                </div>
              ))}
            </div>
          )}
        </div>
      </div>
    </div>
  );
};

export default ChessGame;