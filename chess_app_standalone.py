#!/usr/bin/env python3
"""
Standalone Chess App with ML-Powered AI

A complete Tkinter GUI chess application that uses the trained neural network
for position evaluation. Falls back to traditional minimax if ML is unavailable.

Usage:
    python chess_app_standalone.py

Requirements:
    - chess, torch, tkinter
    - Trained model at: models/production/chess_evaluator.pt (optional)
"""

import math
import threading
import sys
from pathlib import Path
from typing import Optional, Tuple, List
import chess

# Add src to path for imports
sys.path.insert(0, str(Path(__file__).parent))

# Try to import ML components
try:
    from src.ml.models.cnn_evaluator import CNNChessEvaluator
    from src.ml.inference.engine import ChessInferenceEngine
    ML_AVAILABLE = True
except ImportError:
    print("ML components not available, using traditional evaluation only")
    ML_AVAILABLE = False

try:
    import tkinter as tk
    from tkinter import ttk, messagebox
except ImportError:
    print("Tkinter not available. Install with: pip install tk")
    sys.exit(1)

# ============================================================================
# CHESS ENGINE
# ============================================================================

PIECE_VALUES = {
    chess.PAWN: 100,
    chess.KNIGHT: 320,
    chess.BISHOP: 330,
    chess.ROOK: 500,
    chess.QUEEN: 900,
    chess.KING: 0,
}

PAWN_TABLE = [
    0, 0, 0, 0, 0, 0, 0, 0,
    50, 50, 50, 50, 50, 50, 50, 50,
    10, 10, 20, 30, 30, 20, 10, 10,
    5, 5, 10, 25, 25, 10, 5, 5,
    0, 0, 0, 20, 20, 0, 0, 0,
    5, -5, -10, 0, 0, -10, -5, 5,
    5, 10, 10, -20, -20, 10, 10, 5,
    0, 0, 0, 0, 0, 0, 0, 0,
]

KNIGHT_TABLE = [
    -50, -40, -30, -30, -30, -30, -40, -50,
    -40, -20, 0, 5, 5, 0, -20, -40,
    -30, 5, 10, 15, 15, 10, 5, -30,
    -30, 0, 15, 20, 20, 15, 0, -30,
    -30, 5, 15, 20, 20, 15, 5, -30,
    -30, 0, 10, 15, 15, 10, 0, -30,
    -40, -20, 0, 0, 0, 0, -20, -40,
    -50, -40, -30, -30, -30, -30, -40, -50,
]

BISHOP_TABLE = [
    -20, -10, -10, -10, -10, -10, -10, -20,
    -10, 5, 0, 0, 0, 0, 5, -10,
    -10, 10, 10, 10, 10, 10, 10, -10,
    -10, 0, 10, 10, 10, 10, 0, -10,
    -10, 5, 5, 10, 10, 5, 5, -10,
    -10, 0, 5, 10, 10, 5, 0, -10,
    -10, 0, 0, 0, 0, 0, 0, -10,
    -20, -10, -10, -10, -10, -10, -10, -20,
]

ROOK_TABLE = [
    0, 0, 0, 5, 5, 0, 0, 0,
    -5, 0, 0, 0, 0, 0, 0, -5,
    -5, 0, 0, 0, 0, 0, 0, -5,
    -5, 0, 0, 0, 0, 0, 0, -5,
    -5, 0, 0, 0, 0, 0, 0, -5,
    -5, 0, 0, 0, 0, 0, 0, -5,
    5, 10, 10, 10, 10, 10, 10, 5,
    0, 0, 0, 0, 0, 0, 0, 0,
]

QUEEN_TABLE = [
    -20, -10, -10, -5, -5, -10, -10, -20,
    -10, 0, 5, 0, 0, 0, 0, -10,
    -10, 5, 5, 5, 5, 5, 0, -10,
    -5, 0, 5, 5, 5, 5, 0, -5,
    0, 0, 5, 5, 5, 5, 0, -5,
    -10, 0, 5, 5, 5, 5, 0, -10,
    -10, 0, 0, 0, 0, 0, 0, -10,
    -20, -10, -10, -5, -5, -10, -10, -20,
]

KING_TABLE = [
    -30, -40, -40, -50, -50, -40, -40, -30,
    -30, -40, -40, -50, -50, -40, -40, -30,
    -30, -40, -40, -50, -50, -40, -40, -30,
    -30, -40, -40, -50, -50, -40, -40, -30,
    -20, -30, -30, -40, -40, -30, -30, -20,
    -10, -20, -20, -20, -20, -20, -20, -10,
    20, 20, 0, 0, 0, 0, 20, 20,
    20, 30, 10, 0, 0, 10, 30, 20,
]

PST = {
    chess.PAWN: PAWN_TABLE,
    chess.KNIGHT: KNIGHT_TABLE,
    chess.BISHOP: BISHOP_TABLE,
    chess.ROOK: ROOK_TABLE,
    chess.QUEEN: QUEEN_TABLE,
    chess.KING: KING_TABLE
}

MATE_VALUE = 10_000


def evaluate_board_raw(board: chess.Board, ml_engine=None, evaluator_used=None) -> int:
    """ML-backed evaluation. Falls back to heuristic if ML unavailable.
    
    Args:
        board: Chess board position
        ml_engine: Optional ML inference engine
        evaluator_used: Optional list to track which evaluator was used ['ml'] or ['heuristic']
    
    Returns:
        Evaluation score in centipawns
    """
    # Try ML evaluator if available
    if ml_engine is not None:
        try:
            ml_score = ml_engine.evaluate_position(board.fen())
            if evaluator_used is not None:
                evaluator_used[0] = 'ml'
            return int(ml_score)
        except Exception:
            pass  # Fall through to heuristic
    
    # Fallback: traditional heuristic
    if evaluator_used is not None:
        evaluator_used[0] = 'heuristic'
    if board.is_game_over():
        outcome = board.outcome()
        if outcome is None or outcome.winner is None:
            return 0
        return MATE_VALUE if outcome.winner == chess.WHITE else -MATE_VALUE

    score = 0
    for sq, piece in board.piece_map().items():
        base = PIECE_VALUES[piece.piece_type]
        if piece.color == chess.WHITE:
            score += base + PST[piece.piece_type][sq]
        else:
            score -= base + PST[piece.piece_type][chess.square_mirror(sq)]
    return score


def eval_for_color(board: chess.Board, ai_color: chess.Color, ml_engine=None, evaluator_used=None) -> int:
    raw = evaluate_board_raw(board, ml_engine, evaluator_used)
    return raw if ai_color == chess.WHITE else -raw


def move_order_key(board: chess.Board, move: chess.Move, ml_engine=None) -> int:
    score = 0
    if board.is_capture(move):
        captured = board.piece_type_at(move.to_square)
        attacker = board.piece_type_at(move.from_square)
        if captured:
            score += 10 * PIECE_VALUES[captured] - PIECE_VALUES.get(attacker, 0)
        else:
            score += 500
    if move.promotion:
        score += PIECE_VALUES.get(move.promotion, 0)
    board.push(move)
    if board.is_check():
        score += 50
    board.pop()
    return score


def ordered_moves(board: chess.Board, ml_engine=None) -> List[chess.Move]:
    ms = list(board.legal_moves)
    ms.sort(key=lambda m: move_order_key(board, m, ml_engine), reverse=True)
    return ms


def minimax(board: chess.Board, depth: int, alpha: int, beta: int, ai_color: chess.Color, ml_engine=None, evaluator_used=None) -> Tuple[int, Optional[chess.Move]]:
    if depth == 0 or board.is_game_over():
        return eval_for_color(board, ai_color, ml_engine, evaluator_used), None

    maximizing = (board.turn == ai_color)
    best_move = None

    if maximizing:
        best = -math.inf
        for mv in ordered_moves(board, ml_engine):
            board.push(mv)
            val, _ = minimax(board, depth - 1, alpha, beta, ai_color, ml_engine, evaluator_used)
            board.pop()
            if val > best:
                best, best_move = val, mv
            alpha = max(alpha, best)
            if beta <= alpha:
                break
        return int(best), best_move
    else:
        best = math.inf
        for mv in ordered_moves(board, ml_engine):
            board.push(mv)
            val, _ = minimax(board, depth - 1, alpha, beta, ai_color, ml_engine, evaluator_used)
            board.pop()
            if val < best:
                best, best_move = val, mv
            beta = min(beta, best)
            if beta <= alpha:
                break
        return int(best), best_move


def best_move(board: chess.Board, depth: int, ai_color: chess.Color, ml_engine=None, evaluator_used=None) -> Optional[chess.Move]:
    score, mv = minimax(board, depth, -math.inf, math.inf, ai_color, ml_engine, evaluator_used)
    return mv


# ============================================================================
# GUI
# ============================================================================

PIECE_SYMBOLS = {
    'P': '♙', 'N': '♘', 'B': '♗', 'R': '♖', 'Q': '♕', 'K': '♔',
    'p': '♟', 'n': '♞', 'b': '♝', 'r': '♜', 'q': '♛', 'k': '♚',
}


class ChessAppGUI:
    def __init__(self, root):
        self.root = root
        self.root.title("Chess ML Engine")
        
        # Chess state
        self.board = chess.Board()
        self.selected_square = None
        self.ai_depth = 3
        self.human_color = chess.WHITE
        self.ai_color = chess.BLACK
        self.using_ml = ML_AVAILABLE
        self.ml_engine = None
        self.highlight_moves = set()
        self.ai_thinking = False
        self.last_evaluator_used = None  # Track which evaluator was used for last move
        
        # Try to load ML model
        if ML_AVAILABLE:
            try:
                model_path = Path('models/production/chess_evaluator.pt')
                if model_path.exists():
                    print("Loading trained ML model...")
                    self.ml_engine = ChessInferenceEngine(model_path=str(model_path))
                    print("ML model loaded!")
                else:
                    print("No trained model found. Using heuristic evaluation.")
                    self.using_ml = False
            except Exception as e:
                print(f"Error loading ML model: {e}")
                print("Falling back to heuristic evaluation.")
                self.using_ml = False
        
        # Create GUI
        self.create_widgets()
        self.update_board()
        
        # If AI goes first
        if self.board.turn == self.ai_color:
            self.make_ai_move()
    
    def create_widgets(self):
        """Create and arrange GUI widgets."""
        # Main frame
        main_frame = ttk.Frame(self.root, padding="10")
        main_frame.grid(row=0, column=0)
        
        # Title
        title_label = ttk.Label(main_frame, text="Chess ML Engine", font=('Arial', 16, 'bold'))
        title_label.grid(row=0, column=0, columnspan=2, pady=5)
        
        # Info label
        eval_mode = "ML-Powered" if self.using_ml else "Traditional Heuristic"
        info_text = f"Mode: {eval_mode}  |  AI Depth: {self.ai_depth}"
        self.info_label = ttk.Label(main_frame, text=info_text, font=('Arial', 10))
        self.info_label.grid(row=1, column=0, columnspan=2, pady=5)
        
        # Board frame
        board_frame = ttk.Frame(main_frame)
        board_frame.grid(row=2, column=0, columnspan=2, pady=10)
        
        # Create board with labels (files a-h and ranks 1-8) directly in the board grid
        # Ensure each square column/row has the same size so labels are centered
        cell_size = 46
        for c in range(10):
            board_frame.grid_columnconfigure(c, minsize=(cell_size if 1 <= c <= 8 else 18), uniform='board')
        for r in range(10):
            board_frame.grid_rowconfigure(r, minsize=(cell_size if 1 <= r <= 8 else 18), uniform='board')

        # Top file labels (a-h)
        for col in range(8):
            ttk.Label(board_frame, text=chr(ord('a') + col), font=('Arial', 9)).grid(row=0, column=col + 1, sticky='n', padx=0, pady=0)

        # Bottom file labels (a-h)
        for col in range(8):
            ttk.Label(board_frame, text=chr(ord('a') + col), font=('Arial', 9)).grid(row=9, column=col + 1, sticky='s', padx=0, pady=0)

        # Left and right rank labels (8-1)
        for row in range(8):
            ttk.Label(board_frame, text=str(8 - row), font=('Arial', 9)).grid(row=row + 1, column=0, sticky='e', padx=0, pady=0)
            ttk.Label(board_frame, text=str(8 - row), font=('Arial', 9)).grid(row=row + 1, column=9, sticky='w', padx=0, pady=0)

        # Create board squares (place at rows 1..8, cols 1..8)
        self.squares = {}
        for row in range(8):
            for col in range(8):
                # Calculate square index
                sq_idx = chess.square(col, 7 - row)

                # Create button (use tk.Button to allow background color changes)
                sq = tk.Button(
                    board_frame,
                    text="",
                    command=lambda s=sq_idx: self.square_clicked(s)
                )
                sq.grid(row=row + 1, column=col + 1, padx=1, pady=1, sticky='nsew')
                self.squares[sq_idx] = sq
        
        # Control buttons
        button_frame = ttk.Frame(main_frame)
        button_frame.grid(row=3, column=0, columnspan=2, pady=10)
        
        self.new_btn = ttk.Button(button_frame, text="New Game", command=self.new_game)
        self.new_btn.pack(side=tk.LEFT, padx=5)
        self.undo_btn = ttk.Button(button_frame, text="Undo", command=self.undo_move)
        self.undo_btn.pack(side=tk.LEFT, padx=5)
        
        # Depth control
        depth_frame = ttk.Frame(main_frame)
        depth_frame.grid(row=4, column=0, columnspan=2, pady=5)
        
        ttk.Label(depth_frame, text="AI Depth:").pack(side=tk.LEFT, padx=5)
        self.depth_var = tk.IntVar(value=self.ai_depth)
        self.depth_spinbox = ttk.Spinbox(depth_frame, from_=2, to=5, textvariable=self.depth_var, width=5)
        self.depth_spinbox.pack(side=tk.LEFT, padx=5)
        
        def update_depth():
            self.ai_depth = int(self.depth_var.get())
            mode_text = "ML-Powered" if self.using_ml else "Traditional Heuristic"
            self.info_label.configure(text=f"Mode: {mode_text}  |  AI Depth: {self.ai_depth}")
        
        self.depth_spinbox.configure(command=lambda: update_depth())
        
        # Status label
        self.status_label = ttk.Label(main_frame, text="White to move", font=('Arial', 10))
        self.status_label.grid(row=5, column=0, columnspan=2, pady=10)
        
        # Evaluator status label (shows which evaluator was used for last move)
        self.evaluator_status_label = ttk.Label(main_frame, text="", font=('Arial', 9), foreground='gray')
        self.evaluator_status_label.grid(row=6, column=0, columnspan=2, pady=2)
        
        # Candidate list (AI move options and scores)
        ttk.Label(main_frame, text="AI Candidates:", font=('Arial', 10, 'bold')).grid(row=7, column=0, columnspan=2)
        self.candidates_tree = ttk.Treeview(main_frame, columns=("move", "score"), show='headings', height=6)
        self.candidates_tree.heading("move", text="Move")
        self.candidates_tree.heading("score", text="Score (cp)")
        self.candidates_tree.column("move", width=120, anchor='center')
        self.candidates_tree.column("score", width=100, anchor='e')
        self.candidates_tree.grid(row=8, column=0, columnspan=2, pady=4, sticky='ew')

        # Move list
        ttk.Label(main_frame, text="Move History:", font=('Arial', 10, 'bold')).grid(row=9, column=0, columnspan=2)
        
        move_frame = ttk.Frame(main_frame)
        move_frame.grid(row=10, column=0, columnspan=2, pady=5)
        
        self.move_list = tk.Text(move_frame, width=40, height=10, wrap=tk.WORD, state=tk.DISABLED)
        scrollbar = ttk.Scrollbar(move_frame, orient=tk.VERTICAL, command=self.move_list.yview)
        self.move_list.configure(yscrollcommand=scrollbar.set)
        self.move_list.pack(side=tk.LEFT, fill=tk.BOTH, expand=True)
        scrollbar.pack(side=tk.RIGHT, fill=tk.Y)
        
        self.move_number = 1
    
    def update_board(self):
        """Update the visual board representation."""
        for row in range(8):
            for col in range(8):
                sq_idx = chess.square(col, 7 - row)
                piece = self.board.piece_at(sq_idx)
                
                # Set color
                is_light = (row + col) % 2 == 0
                bg_color = "#F0D9B5" if is_light else "#B58863"
                fg_color = "#000000"
                
                # Set piece symbol
                if piece:
                    symbol = PIECE_SYMBOLS.get(piece.symbol(), "?")
                    text = symbol
                    # Color-code sides: human vs AI
                    if piece.color == self.human_color:
                        fg_color = "#1E90FF"  # DodgerBlue
                    else:
                        fg_color = "#D32F2F"  # Red
                else:
                    text = ""
                
                # Highlight selected square
                if sq_idx == self.selected_square:
                    bg_color = "#F6F67A"
                # Highlight legal target squares for selected piece
                elif sq_idx in self.highlight_moves:
                    bg_color = "#A5D6A7"  # light green
                
                self.squares[sq_idx].configure(text=text, background=bg_color, fg=fg_color)
        
        # Update status
        if self.board.is_game_over():
            outcome = self.board.outcome()
            if outcome and outcome.winner:
                winner = "White" if outcome.winner == chess.WHITE else "Black"
                status = f"{winner} wins!"
            else:
                status = "Draw!"
        elif self.board.is_check():
            side = "White" if self.board.turn == chess.WHITE else "Black"
            status = f"{side} to move (CHECK!)"
        else:
            side = "White" if self.board.turn == chess.WHITE else "Black"
            status = f"{side} to move"
        
        self.status_label.configure(text=status)
    
    def square_clicked(self, sq_idx):
        """Handle square click."""
        if self.board.is_game_over():
            return
        
        # If AI's turn, ignore clicks
        if self.board.turn == self.ai_color:
            return
        
        # If no selection yet, select this square
        if self.selected_square is None:
            piece = self.board.piece_at(sq_idx)
            # Must click own piece
            if piece and piece.color == self.human_color:
                self.selected_square = sq_idx
                # Compute and show legal moves for this piece
                self.highlight_moves = set(
                    m.to_square for m in self.board.legal_moves if m.from_square == sq_idx
                )
                self.update_board()
            return
        
        # If clicking same square, deselect
        if sq_idx == self.selected_square:
            self.selected_square = None
            self.highlight_moves = set()
            self.update_board()
            return
        
        # Try to make move
        from_sq = self.selected_square
        to_sq = sq_idx
        
        # Check if it's a promotion move
        move = None
        for test_move in self.board.legal_moves:
            if test_move.from_square == from_sq and test_move.to_square == to_sq:
                if test_move.promotion:
                    # Ask for promotion piece
                    choice = self.get_promotion_choice()
                    if choice:
                        move = chess.Move(from_sq, to_sq, promotion=choice)
                else:
                    move = test_move
                break
        
        if move and self.board.is_legal(move):
            self.make_move(move)
        else:
            # Invalid move, deselect
            self.selected_square = None
            self.highlight_moves = set()
            self.update_board()
    
    def get_promotion_choice(self):
        """Get promotion piece from user."""
        dialog = tk.Toplevel(self.root)
        dialog.title("Promote Pawn")
        dialog.transient(self.root)
        dialog.grab_set()
        
        choice = None
        
        def select(piece_type):
            nonlocal choice
            choice = piece_type
            dialog.destroy()
        
        ttk.Label(dialog, text="Promote to:", font=('Arial', 12)).pack(pady=10)
        
        button_frame = ttk.Frame(dialog)
        button_frame.pack(pady=10)
        
        ttk.Button(button_frame, text="Queen", command=lambda: select(chess.QUEEN)).pack(side=tk.LEFT, padx=5)
        ttk.Button(button_frame, text="Rook", command=lambda: select(chess.ROOK)).pack(side=tk.LEFT, padx=5)
        ttk.Button(button_frame, text="Bishop", command=lambda: select(chess.BISHOP)).pack(side=tk.LEFT, padx=5)
        ttk.Button(button_frame, text="Knight", command=lambda: select(chess.KNIGHT)).pack(side=tk.LEFT, padx=5)
        
        dialog.wait_window()
        return choice
    
    def make_move(self, move):
        """Make a move and update display."""
        san = self.board.san(move)
        self.board.push(move)
        
        # Add to move history
        self.move_list.configure(state=tk.NORMAL)
        self.move_list.insert(tk.END, f"{self.move_number}. {san}\n")
        self.move_number += 1
        self.move_list.see(tk.END)
        self.move_list.configure(state=tk.DISABLED)
        
        self.selected_square = None
        self.highlight_moves = set()
        self.update_board()
        
        # Clear evaluator status if human move (will be updated when AI responds)
        if self.board.turn == self.ai_color:
            self.evaluator_status_label.configure(text="")
        
        # If game not over and AI's turn, make AI move
        if not self.board.is_game_over() and self.board.turn == self.ai_color:
            self.root.after(500, self.make_ai_move)  # Small delay for visual clarity
    
    def make_ai_move(self):
        """AI calculates and makes move."""
        if self.board.is_game_over() or self.ai_thinking:
            return
        
        # Mark UI as busy
        self.ai_thinking = True
        self.status_label.configure(text="AI thinking...")
        self.depth_spinbox.configure(state=tk.DISABLED)
        self.new_btn.configure(state=tk.DISABLED)
        self.undo_btn.configure(state=tk.DISABLED)

        def compute():
            evaluator_tracker = [None]  # Track which evaluator was used
            try:
                # Snapshot current position
                root_board = self.board.copy()
                # Compute candidate scores (one-ply ML/heuristic eval for UI)
                candidate_scores = []
                for m in root_board.legal_moves:
                    root_board.push(m)
                    # Create fresh tracker for each evaluation to get accurate results
                    move_tracker = [None]
                    # Evaluate position after move from AI's perspective
                    # Positive means good for AI color
                    s = eval_for_color(root_board, self.ai_color, self.ml_engine, move_tracker)
                    root_board.pop()
                    candidate_scores.append((m, float(s)))  # Keep as float for precision

                # Select best move via full search (use main tracker)
                mv = best_move(self.board, self.ai_depth, self.ai_color, self.ml_engine, evaluator_tracker)
                evaluator_used = evaluator_tracker[0] if evaluator_tracker[0] else 'heuristic'
                # Prepare UI-friendly candidate list with SAN strings sorted by score desc
                # Recompute SAN on a fresh copy because SAN depends on the board state
                san_board = self.board.copy()
                ui_candidates = []
                for m, s in candidate_scores:
                    san_str = san_board.san(m)
                    ui_candidates.append((san_str, s, m))
                ui_candidates.sort(key=lambda x: x[1], reverse=True)
            except Exception:
                mv = None
                evaluator_used = 'heuristic'
                ui_candidates = []
            # Apply on UI thread
            def apply_move():
                # Compute chosen_san BEFORE make_move modifies the board
                chosen_san = None
                if mv is not None:
                    # Get SAN from a copy of the board before making the move
                    pre_move_board = self.board.copy()
                    chosen_san = pre_move_board.san(mv)
                
                # Update candidate tree (always refresh, even if no move)
                for item in self.candidates_tree.get_children():
                    self.candidates_tree.delete(item)
                
                # Populate candidate list
                for san_str, score_cp, m in ui_candidates:
                    label = san_str
                    if chosen_san and san_str == chosen_san:
                        label = f"{san_str}  ← chosen"
                    # Format score as float with 1 decimal place
                    score_display = f"{score_cp:+.1f}" if abs(score_cp) >= 0.1 else f"{score_cp:.2f}"
                    self.candidates_tree.insert('', 'end', values=(label, score_display))
                
                # Now make the move and update status
                if mv:
                    self.last_evaluator_used = evaluator_used
                    self.make_move(mv)
                    # Update evaluator status
                    if evaluator_used == 'ml':
                        self.evaluator_status_label.configure(
                            text="Last AI move: ML evaluation ✓", 
                            foreground='#2E7D32'  # Green
                        )
                    else:
                        self.evaluator_status_label.configure(
                            text="Last AI move: Heuristic evaluation", 
                            foreground='#666666'  # Gray
                        )
                self.ai_thinking = False
                self.depth_spinbox.configure(state=tk.NORMAL)
                self.new_btn.configure(state=tk.NORMAL)
                self.undo_btn.configure(state=tk.NORMAL)
                self.update_board()
            self.root.after(0, apply_move)

        threading.Thread(target=compute, daemon=True).start()
    
    def new_game(self):
        """Start a new game."""
        self.board = chess.Board()
        self.selected_square = None
        self.highlight_moves = set()
        self.move_list.configure(state=tk.NORMAL)
        self.move_list.delete(1.0, tk.END)
        self.move_list.configure(state=tk.DISABLED)
        self.move_number = 1
        self.last_evaluator_used = None
        self.evaluator_status_label.configure(text="")
        # Clear candidate list
        for item in self.candidates_tree.get_children():
            self.candidates_tree.delete(item)
        self.update_board()
        
        if self.board.turn == self.ai_color:
            self.root.after(500, self.make_ai_move)
    
    def undo_move(self):
        """Undo last move."""
        if len(self.board.move_stack) > 0:
            self.board.pop()
            if len(self.board.move_stack) > 0 and self.ai_color:
                self.board.pop()  # Undo both human and AI moves
            self.selected_square = None
            self.highlight_moves = set()
            self.update_board()


def main():
    """Main entry point."""
    root = tk.Tk()
    app = ChessAppGUI(root)
    root.mainloop()


if __name__ == "__main__":
    main()

