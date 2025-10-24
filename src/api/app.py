"""
FastAPI application for chess ML engine.

Provides REST API for:
- Position evaluation
- Best move suggestions
- Game management
- Analysis
"""

from fastapi import FastAPI, HTTPException
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel
import chess
from typing import List, Optional, Dict
import os
from pathlib import Path

# Import our modules
from ..ml.inference.engine import ChessInferenceEngine
from ..ml.models.cnn_evaluator import CNNChessEvaluator

# Initialize FastAPI app
app = FastAPI(
    title="Chess ML Engine API",
    description="Machine Learning powered chess evaluation API",
    version="1.0.0"
)

# CORS middleware
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],  # In production, specify actual origins
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

# Global inference engine (initialized on startup)
inference_engine: Optional[ChessInferenceEngine] = None


# Pydantic models for request/response
class EvaluationRequest(BaseModel):
    fen: str


class EvaluationResponse(BaseModel):
    fen: str
    evaluation: float
    evaluation_text: str


class BestMoveRequest(BaseModel):
    fen: str
    top_k: int = 3


class MoveEvaluation(BaseModel):
    move: str
    evaluation: float
    san: str


class BestMoveResponse(BaseModel):
    fen: str
    suggestions: List[MoveEvaluation]


class GameState(BaseModel):
    fen: str
    legal_moves: List[str]
    is_game_over: bool
    outcome: Optional[str] = None
    turn: str


# Startup event
@app.on_event("startup")
async def startup_event():
    """Initialize model on startup."""
    global inference_engine

    # Try to load production model
    model_path = Path("models/production/chess_evaluator.pt")

    if model_path.exists():
        print(f"Loading model from {model_path}")
        try:
            inference_engine = ChessInferenceEngine(model_path=str(model_path))
            print("Model loaded successfully!")
        except Exception as e:
            print(f"Error loading model: {e}")
            print("Creating new model for demo purposes...")
            # Create a new untrained model for demo
            model = CNNChessEvaluator()
            inference_engine = ChessInferenceEngine(model=model)
    else:
        print("No pre-trained model found. Creating new model for demo...")
        model = CNNChessEvaluator()
        inference_engine = ChessInferenceEngine(model=model)


# Root endpoint
@app.get("/")
async def root():
    """Root endpoint with API information."""
    return {
        "name": "Chess ML Engine API",
        "version": "1.0.0",
        "status": "running",
        "model_loaded": inference_engine is not None,
        "endpoints": {
            "docs": "/docs",
            "evaluate": "/api/evaluate",
            "best_move": "/api/best_move",
            "game_state": "/api/game_state"
        }
    }


# Health check
@app.get("/health")
async def health_check():
    """Health check endpoint."""
    return {
        "status": "healthy",
        "model_loaded": inference_engine is not None
    }


# Evaluation endpoint
@app.post("/api/evaluate", response_model=EvaluationResponse)
async def evaluate_position(request: EvaluationRequest):
    """
    Evaluate a chess position.

    Returns the evaluation in centipawns (100 = 1 pawn advantage for white).
    """
    if inference_engine is None:
        raise HTTPException(status_code=503, detail="Model not loaded")

    try:
        # Validate FEN
        board = chess.Board(request.fen)

        # Evaluate
        evaluation = inference_engine.evaluate_position(request.fen)

        # Create human-readable evaluation text
        if abs(evaluation) < 50:
            eval_text = "Equal position"
        elif evaluation > 0:
            eval_text = f"White is better by {abs(evaluation) / 100:.2f} pawns"
        else:
            eval_text = f"Black is better by {abs(evaluation) / 100:.2f} pawns"

        if abs(evaluation) > 5000:
            eval_text += " (winning position)"

        return EvaluationResponse(
            fen=request.fen,
            evaluation=evaluation,
            evaluation_text=eval_text
        )

    except ValueError as e:
        raise HTTPException(status_code=400, detail=f"Invalid FEN: {str(e)}")
    except Exception as e:
        raise HTTPException(status_code=500, detail=f"Evaluation error: {str(e)}")


# Best move endpoint
@app.post("/api/best_move", response_model=BestMoveResponse)
async def get_best_move(request: BestMoveRequest):
    """
    Get best move suggestions for a position.

    Returns top-k moves ranked by evaluation.
    """
    if inference_engine is None:
        raise HTTPException(status_code=503, detail="Model not loaded")

    try:
        # Validate FEN
        board = chess.Board(request.fen)

        # Get best moves
        suggestions = inference_engine.suggest_best_move(board, request.top_k)

        # Format response
        move_evals = []
        for move, evaluation in suggestions:
            move_evals.append(MoveEvaluation(
                move=move.uci(),
                san=board.san(move),
                evaluation=evaluation
            ))

        return BestMoveResponse(
            fen=request.fen,
            suggestions=move_evals
        )

    except ValueError as e:
        raise HTTPException(status_code=400, detail=f"Invalid FEN: {str(e)}")
    except Exception as e:
        raise HTTPException(status_code=500, detail=f"Error getting best move: {str(e)}")


# Game state endpoint
@app.post("/api/game_state", response_model=GameState)
async def get_game_state(request: EvaluationRequest):
    """
    Get current game state for a position.

    Returns legal moves, game status, and turn information.
    """
    try:
        board = chess.Board(request.fen)

        # Get legal moves
        legal_moves = [move.uci() for move in board.legal_moves]

        # Check game status
        is_over = board.is_game_over()
        outcome = None
        if is_over:
            result = board.outcome()
            if result is None or result.winner is None:
                outcome = "Draw"
            elif result.winner == chess.WHITE:
                outcome = "White wins"
            else:
                outcome = "Black wins"

        return GameState(
            fen=request.fen,
            legal_moves=legal_moves,
            is_game_over=is_over,
            outcome=outcome,
            turn="white" if board.turn == chess.WHITE else "black"
        )

    except ValueError as e:
        raise HTTPException(status_code=400, detail=f"Invalid FEN: {str(e)}")
    except Exception as e:
        raise HTTPException(status_code=500, detail=f"Error getting game state: {str(e)}")


# Cache stats endpoint
@app.get("/api/cache_stats")
async def get_cache_stats():
    """Get cache performance statistics."""
    if inference_engine is None:
        raise HTTPException(status_code=503, detail="Model not loaded")

    return inference_engine.get_cache_stats()


# Clear cache endpoint
@app.post("/api/clear_cache")
async def clear_cache():
    """Clear the evaluation cache."""
    if inference_engine is None:
        raise HTTPException(status_code=503, detail="Model not loaded")

    inference_engine.clear_cache()
    return {"status": "Cache cleared"}


if __name__ == "__main__":
    import uvicorn
    uvicorn.run(app, host="0.0.0.0", port=8000)
