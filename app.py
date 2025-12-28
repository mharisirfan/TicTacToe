# app.py
# Streamlit UI for FIFO 3-piece Tic-Tac-Toe (EX2)
# Based on the user's full updated solution logic. :contentReference[oaicite:1]{index=1}

from __future__ import annotations
from dataclasses import dataclass
from collections import deque
from typing import Tuple, List, Dict, Optional, Set

import streamlit as st
import matplotlib.pyplot as plt

EMPTY = "."
X = "X"
O = "O"

WIN_LINES = [
    (0, 1, 2), (3, 4, 5), (6, 7, 8),  # rows
    (0, 3, 6), (1, 4, 7), (2, 5, 8),  # cols
    (0, 4, 8), (2, 4, 6)              # diagonals
]


# ============================================================
# State definition
# ============================================================
@dataclass(frozen=True)
class State:
    board: Tuple[str, ...]        # length 9, '.', 'X', 'O'
    turn: str                     # 'X' or 'O' (player to move)
    xq: Tuple[int, ...]           # positions of X, oldest -> newest
    oq: Tuple[int, ...]           # positions of O, oldest -> newest

    def phase(self) -> str:
        q = self.xq if self.turn == X else self.oq
        return "placement" if len(q) < 3 else "movement"


def empty_state() -> State:
    return State(board=(EMPTY,) * 9, turn=X, xq=(), oq=())


# ============================================================
# Core game engine
# ============================================================
def check_winner(board: Tuple[str, ...]) -> Optional[str]:
    for a, b, c in WIN_LINES:
        if board[a] != EMPTY and board[a] == board[b] == board[c]:
            return board[a]
    return None


def empty_cells(board: Tuple[str, ...]) -> List[int]:
    return [i for i, v in enumerate(board) if v == EMPTY]


def successors(s: State) -> List[State]:
    if check_winner(s.board) is not None:
        return []

    turn = s.turn
    next_turn = O if turn == X else X

    if turn == X:
        q = list(s.xq)
        other_q = s.oq
    else:
        q = list(s.oq)
        other_q = s.xq

    succ: List[State] = []

    if len(q) < 3:
        for pos in empty_cells(s.board):
            nb = list(s.board)
            nb[pos] = turn
            nq = tuple(q + [pos])
            if turn == X:
                succ.append(State(tuple(nb), next_turn, nq, other_q))
            else:
                succ.append(State(tuple(nb), next_turn, other_q, nq))
    else:
        oldest = q[0]
        q_rest = q[1:]

        base = list(s.board)
        base[oldest] = EMPTY

        for pos in empty_cells(tuple(base)):
            nb = list(base)
            nb[pos] = turn
            nq = tuple(q_rest + [pos])
            if turn == X:
                succ.append(State(tuple(nb), next_turn, nq, other_q))
            else:
                succ.append(State(tuple(nb), next_turn, other_q, nq))

    return succ


# ============================================================
# Task 2: Enumerate reachable state space (BFS)
# ============================================================
def enumerate_reachable() -> Tuple[List[State], Dict[State, List[State]], Dict[str, int]]:
    start = empty_state()
    q = deque([start])
    visited: Set[State] = {start}
    adj: Dict[State, List[State]] = {}

    phase_counts = {"placement": 0, "movement": 0}
    terminal_states = 0

    while q:
        s = q.popleft()

        phase_counts[s.phase()] += 1
        if check_winner(s.board) is not None:
            terminal_states += 1
            adj[s] = []
            continue

        nxt = successors(s)
        adj[s] = nxt
        for t in nxt:
            if t not in visited:
                visited.add(t)
                q.append(t)

    summary = {
        "total_states": len(visited),
        "placement_states": phase_counts["placement"],
        "movement_states": phase_counts["movement"],
        "terminal_win_states": terminal_states
    }
    return list(visited), adj, summary


# ============================================================
# Task 3: Minimax classification (ITERATIVE retrograde analysis)
# ============================================================
def minimax_all_iterative(states: List[State], adj: Dict[State, List[State]]) -> Dict[State, int]:
    idx_of = {s: i for i, s in enumerate(states)}
    n = len(states)

    parents: List[List[int]] = [[] for _ in range(n)]
    outdeg = [0] * n
    for s in states:
        i = idx_of[s]
        ch = adj.get(s, [])
        outdeg[i] = len(ch)
        for t in ch:
            parents[idx_of[t]].append(i)

    val: List[Optional[int]] = [None] * n
    remaining_plus1 = [0] * n
    dq = deque()

    for s in states:
        i = idx_of[s]
        if check_winner(s.board) is not None:
            val[i] = -1
            dq.append(i)

    while dq:
        child_i = dq.popleft()
        child_val = val[child_i]
        assert child_val is not None

        for p_i in parents[child_i]:
            if val[p_i] is not None:
                continue

            if child_val == -1:
                val[p_i] = 1
                dq.append(p_i)
            else:
                if child_val == 1:
                    remaining_plus1[p_i] += 1
                if remaining_plus1[p_i] == outdeg[p_i] and outdeg[p_i] > 0:
                    val[p_i] = -1
                    dq.append(p_i)

    for i in range(n):
        if val[i] is None:
            val[i] = 0

    return {states[i]: val[i] for i in range(n)}


# ============================================================
# Helpers for UI
# ============================================================
def list_legal_destinations(s: State) -> List[int]:
    if check_winner(s.board) is not None:
        return []
    if s.phase() == "placement":
        return empty_cells(s.board)

    b = list(s.board)
    oldest = s.xq[0] if s.turn == X else s.oq[0]
    b[oldest] = EMPTY
    return empty_cells(tuple(b))


def apply_move(s: State, dest: int) -> Optional[State]:
    if check_winner(s.board) is not None:
        return None
    legal = set(list_legal_destinations(s))
    if dest not in legal:
        return None

    turn = s.turn
    next_turn = O if turn == X else X

    if turn == X:
        q = list(s.xq)
        other_q = s.oq
    else:
        q = list(s.oq)
        other_q = s.xq

    nb = list(s.board)

    if len(q) < 3:
        nb[dest] = turn
        nq = tuple(q + [dest])
    else:
        oldest = q[0]
        nb[oldest] = EMPTY
        nb[dest] = turn
        nq = tuple(q[1:] + [dest])

    if turn == X:
        return State(tuple(nb), next_turn, nq, other_q)
    else:
        return State(tuple(nb), next_turn, other_q, nq)


def choose_ai_move(s: State, value: Dict[State, int], adj: Dict[State, List[State]]) -> int:
    moves = adj.get(s, successors(s))
    if not moves:
        return -1

    turn = s.turn

    def dest_from_transition(s0: State, s1: State) -> int:
        return s1.xq[-1] if turn == X else s1.oq[-1]

    best = None
    for t in moves:
        if value.get(t, 0) == -1:
            best = t
            break
    if best is None:
        for t in moves:
            if value.get(t, 0) == 0:
                best = t
                break
    if best is None:
        best = moves[0]

    return dest_from_transition(s, best)


def pretty_board(board: Tuple[str, ...]) -> str:
    rows = [" ".join(board[r * 3:(r + 1) * 3]) for r in range(3)]
    return "\n".join(rows)


def show_plots(summary: Dict[str, int], value: Dict[State, int]) -> plt.Figure:
    counts = {1: 0, 0: 0, -1: 0}
    for v in value.values():
        counts[v] += 1

    fig = plt.figure(figsize=(10, 4))

    ax1 = fig.add_subplot(1, 2, 1)
    ax1.bar(["win(+1)", "draw(0)", "loss(-1)"], [counts[1], counts[0], counts[-1]])
    ax1.set_title("Minimax classification of reachable states")
    ax1.set_ylabel("Number of states")

    ax2 = fig.add_subplot(1, 2, 2)
    ax2.bar(["placement", "movement"], [summary["placement_states"], summary["movement_states"]])
    ax2.set_title("Reachable states by phase")
    ax2.set_ylabel("Number of states")

    fig.tight_layout()
    return fig


# ============================================================
# Precompute (cached)
# ============================================================
@st.cache_data(show_spinner=True)
def precompute():
    states, adj, summary = enumerate_reachable()
    value = minimax_all_iterative(states, adj)
    return states, adj, summary, value


# ============================================================
# Streamlit App
# ============================================================
st.set_page_config(page_title="FIFO 3-piece Tic-Tac-Toe", layout="centered")
st.title("FIFO 3-piece Tic-Tac-Toe (EX2)")

with st.spinner("Precomputing reachable states + minimax (one-time cache)..."):
    states, adj, summary, value = precompute()

# Sidebar controls
st.sidebar.header("Game Settings")
mode = st.sidebar.selectbox("Mode", ["Human vs Human", "Human vs AI"])
human_side = st.sidebar.selectbox("If Human vs AI: you play as", ["X", "O"])
show_analysis = st.sidebar.checkbox("Show analysis (state-space + plots)", value=False)

if "state" not in st.session_state:
    st.session_state.state = empty_state()
if "message" not in st.session_state:
    st.session_state.message = ""
if "auto_ai" not in st.session_state:
    st.session_state.auto_ai = True

colA, colB = st.columns(2)
with colA:
    if st.button("New game / Reset"):
        st.session_state.state = empty_state()
        st.session_state.message = ""
with colB:
    if st.button("AI move now (if it's AI turn)"):
        st.session_state.auto_ai = True

s = st.session_state.state
winner = check_winner(s.board)

# Header info
st.subheader("Current State")
st.text(pretty_board(s.board))
st.write(f"**Turn:** {s.turn}  |  **Phase:** {s.phase()}")
st.write(f"**X queue (oldest→newest):** {[p + 1 for p in s.xq]}")
st.write(f"**O queue (oldest→newest):** {[p + 1 for p in s.oq]}")

if winner is not None:
    st.success(f"Game over! Winner: **{winner}**")
else:
    legal = list_legal_destinations(s)
    st.info(f"Legal destinations: {', '.join(str(i+1) for i in legal)}")

    if s.phase() == "movement":
        oldest = s.xq[0] if s.turn == X else s.oq[0]
        st.write(f"Oldest piece that will be removed automatically: **{s.turn} at {oldest + 1}**")

    # Decide if current player is AI
    ai_turn = False
    if mode == "Human vs AI":
        ai_turn = (s.turn != human_side)

    # Auto-play AI (optional)
    if ai_turn and st.session_state.auto_ai and winner is None:
        dest = choose_ai_move(s, value, adj)
        ns = apply_move(s, dest)
        if ns is not None:
            st.session_state.state = ns
            st.session_state.message = f"AI ({s.turn}) played destination {dest + 1}"
            st.session_state.auto_ai = True
            st.rerun()

    st.write("---")
    st.subheader("Play a Move (click destination)")

    # 3x3 button grid: click chooses destination if legal & if it's your turn
    btn_disabled_base = (winner is not None) or (ai_turn and mode == "Human vs AI")

    for r in range(3):
        cols = st.columns(3)
        for c in range(3):
            idx = r * 3 + c
            label = s.board[idx]
            if label == EMPTY:
                label = str(idx + 1)
            disabled = btn_disabled_base or (idx not in legal)

            if cols[c].button(label, key=f"cell_{idx}", disabled=disabled):
                ns = apply_move(s, idx)
                if ns is None:
                    st.session_state.message = "Illegal move."
                else:
                    st.session_state.state = ns
                    st.session_state.message = f"Played destination {idx + 1}"
                    # after human move, allow auto AI next
                    st.session_state.auto_ai = True
                st.rerun()

# Status message
if st.session_state.message:
    st.toast(st.session_state.message)

# Optional: analysis section
if show_analysis:
    st.write("---")
    st.header("Analysis")

    st.write("**State-space summary**")
    st.json(summary)

    init = empty_state()
    init_val = value[init]
    st.write(f"**Initial empty board value:** {init_val}  ( +1 win, 0 draw, -1 loss )")

    win_c = sum(1 for v in value.values() if v == 1)
    draw_c = sum(1 for v in value.values() if v == 0)
    loss_c = sum(1 for v in value.values() if v == -1)
    st.write(f"Winning states: {win_c} | Drawing states: {draw_c} | Losing states: {loss_c}")

    fig = show_plots(summary, value)
    st.pyplot(fig)
