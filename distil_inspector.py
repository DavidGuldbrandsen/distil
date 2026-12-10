import glob
import html
import os
import sys
import numpy as np
import pyarrow.parquet as pq
from tokenizers import Tokenizer

from PyQt6.QtCore import QPointF, QRectF, Qt, QUrl, pyqtSignal
from PyQt6.QtGui import (
    QColor,
    QFont,
    QKeySequence,
    QPainter,
    QPainterPath,
    QPen,
    QShortcut,
    QTextCharFormat,
    QTextCursor,
)
from PyQt6.QtWidgets import (
    QApplication,
    QComboBox,
    QFileDialog,
    QHBoxLayout,
    QHeaderView,
    QLabel,
    QMainWindow,
    QMessageBox,
    QPushButton,
    QSpinBox,
    QSplitter,
    QTableWidget,
    QTableWidgetItem,
    QTextBrowser,
    QTextEdit,
    QVBoxLayout,
    QWidget,
)

# ==============================================================================
# CONFIGURATION
# ==============================================================================
SHARDS_DIR = r"E:\LLMDatasets\qwen_distil\raw_qwen_p99_k64\ebib1800"
TOKENIZER_JSON = r"E:\LLMDatasets\qwen_distil\tokenizer.json"

LEGACY_FIXED_K = 64
MAX_RENDER_TOKENS = 4096
WINDOW_WIDTH = 1560
WINDOW_HEIGHT = 940
# ==============================================================================

DARK_STYLESHEET = """
QMainWindow, QWidget {
    background-color: #181a1f;
    color: #dcdfe4;
    font-family: "Segoe UI", sans-serif;
    font-size: 13px;
}
QComboBox, QSpinBox, QPushButton {
    background-color: #242830;
    color: #e6e9ef;
    border: 1px solid #3a404d;
    border-radius: 4px;
    padding: 4px 8px;
}
QPushButton:hover { background-color: #303642; }
QPushButton:pressed { background-color: #3b4252; }
QTextEdit, QTextBrowser {
    background-color: #121418;
    color: #e6e9ef;
    border: 1px solid #2e3440;
    border-radius: 4px;
    padding: 8px;
    font-family: "Cascadia Code", "Consolas", monospace;
    font-size: 13px;
}
QTableWidget {
    background-color: #121418;
    alternate-background-color: #171a20;
    gridline-color: #262b34;
    border: 1px solid #2e3440;
    font-family: "Cascadia Code", "Consolas", monospace;
    font-size: 12px;
}
QHeaderView::section {
    background-color: #21252d;
    color: #abb2bf;
    padding: 5px;
    border: 1px solid #2e3440;
    font-weight: bold;
}
QLabel#hudLabel {
    background-color: #1e222a;
    border: 1px solid #2e3440;
    border-radius: 4px;
    padding: 6px 10px;
    font-family: "Cascadia Code", "Consolas", monospace;
    font-size: 12px;
}
"""


def unpack_18bit(buf: bytes, count: int) -> np.ndarray:
    lo_bytes = count * 2
    lo16 = np.frombuffer(buf, dtype=np.uint16, count=count)
    hi_packed = np.frombuffer(buf, dtype=np.uint8, offset=lo_bytes)
    hi2 = np.empty(len(hi_packed) * 4, dtype=np.uint8)
    hi2[0::4] = hi_packed & 0x03
    hi2[1::4] = (hi_packed >> 2) & 0x03
    hi2[2::4] = (hi_packed >> 4) & 0x03
    hi2[3::4] = (hi_packed >> 6) & 0x03
    return lo16.astype(np.uint32) | (hi2[:count].astype(np.uint32) << 16)


def strip_angle_brackets(s: str) -> str:
    return s.replace("<", "").replace(">", "")


def format_token_box(s: str) -> str:
    s = strip_angle_brackets(s)
    return (
        s.replace("\r", "␍")
         .replace("\n", "↵")
         .replace("\t", "⇥")
         .replace(" ", "·")
    )


def format_token_table(s: str) -> str:
    s = strip_angle_brackets(s)
    return repr(s)[1:-1].replace(" ", "·")


def prob_to_bg_hex(prob: float, is_forced: bool, is_selected: bool) -> str:
    if is_selected:
        return "#2b5b84"
    if is_forced:
        return "#5c2020"
    if prob >= 0.50:
        return "#193b26"
    if prob >= 0.10:
        return "#2e3b1f"
    if prob >= 0.01:
        return "#47351b"
    return "#4a2323"


class ClickableTextEdit(QTextEdit):
    charClicked = pyqtSignal(int)

    def __init__(self, parent=None):
        super().__init__(parent)
        self.setReadOnly(True)

    def mousePressEvent(self, event):
        super().mousePressEvent(event)
        if event.button() == Qt.MouseButton.LeftButton:
            cursor = self.cursorForPosition(event.pos())
            self.charClicked.emit(cursor.position())


class ProbDistributionWidget(QWidget):
    """Per-token Top-K Cumulative Coverage Chart (updates on every token click)."""
    def __init__(self, parent=None):
        super().__init__(parent)
        self.setMinimumHeight(210)
        self.probs: np.ndarray = np.array([], dtype=np.float32)
        self.true_rank: int = -1
        self.is_forced: bool = False

    def set_token_probs(self, probs: np.ndarray, true_rank: int = -1, is_forced: bool = False):
        self.probs = np.asarray(probs, dtype=np.float64)
        self.true_rank = true_rank
        self.is_forced = is_forced
        self.update()

    def paintEvent(self, _event):
        p = QPainter(self)
        p.setRenderHint(QPainter.RenderHint.Antialiasing)

        w, h = self.width(), self.height()
        p.fillRect(0, 0, w, h, QColor("#121418"))
        p.setPen(QPen(QColor("#2e3440"), 1))
        p.drawRect(0, 0, w - 1, h - 1)

        if self.probs.size == 0:
            p.setPen(QColor("#7f848e"))
            p.drawText(QRectF(0, 0, w, h), Qt.AlignmentFlag.AlignCenter, "No token selected")
            return

        pad_l, pad_r, pad_t, pad_b = 44, 16, 30, 26
        plot_w = max(10, w - pad_l - pad_r)
        plot_h = max(10, h - pad_t - pad_b)

        k_len = self.probs.size
        cum = np.clip(np.cumsum(self.probs), 0.0, 1.0)
        total_mass = float(cum[-1])
        tail_mass = max(0.0, 1.0 - total_mass)

        def to_px_x(rank_idx: float) -> float:
            return pad_l + (rank_idx / k_len) * plot_w

        def to_px_y(val_01: float) -> float:
            return pad_t + plot_h * (1.0 - np.clip(val_01, 0.0, 1.0))

        # Red top band = Missed Tail Mass
        y_top = to_px_y(total_mass)
        if tail_mass > 0.001:
            p.fillRect(QRectF(pad_l, pad_t, plot_w, max(1.0, y_top - pad_t)), QColor(178, 56, 56, 48))

        # Gridlines
        p.setPen(QPen(QColor("#232833"), 1, Qt.PenStyle.DotLine))
        for pct in (0.25, 0.50, 0.75, 1.0):
            gy = to_px_y(pct)
            p.drawLine(QPointF(pad_l, gy), QPointF(pad_l + plot_w, gy))

        # Individual probability bars
        bar_w = plot_w / k_len
        for idx in range(k_len):
            val = float(self.probs[idx])
            if val <= 0.0:
                continue
            bx = pad_l + idx * bar_w
            by = to_px_y(val)
            bh = (pad_t + plot_h) - by
            if idx == self.true_rank:
                color = QColor("#e06c75") if self.is_forced else QColor("#98c379")
            else:
                color = QColor(97, 175, 239, 130)
            p.fillRect(QRectF(bx + 0.5, by, max(1.0, bar_w - 1.0), max(1.0, bh)), color)

        # Cumulative probability curve
        curve = QPainterPath()
        curve.moveTo(QPointF(to_px_x(0.5), to_px_y(float(cum[0]))))
        for idx in range(1, k_len):
            curve.lineTo(QPointF(to_px_x(idx + 0.5), to_px_y(float(cum[idx]))))
        p.setPen(QPen(QColor("#61afef"), 2.0))
        p.drawPath(curve)

        p.setPen(QPen(QColor("#e5c07b"), 1.2, Qt.PenStyle.DashLine))
        p.drawLine(QPointF(pad_l, y_top), QPointF(pad_l + plot_w, y_top))

        # Axes
        p.setPen(QPen(QColor("#4b5263"), 1))
        p.drawLine(QPointF(pad_l, pad_t + plot_h), QPointF(pad_l + plot_w, pad_t + plot_h))
        p.drawLine(QPointF(pad_l, pad_t), QPointF(pad_l, pad_t + plot_h))

        p.setFont(QFont("Cascadia Code", 8))
        p.setPen(QColor("#abb2bf"))
        for pct in (0.0, 0.5, 1.0):
            gy = to_px_y(pct)
            p.drawText(QRectF(2, gy - 8, pad_l - 6, 16), Qt.AlignmentFlag.AlignRight | Qt.AlignmentFlag.AlignVCenter, f"{int(pct*100)}%")

        ticks = sorted(set([1, k_len] + [r for r in (4, 8, 16, 32, 48, 64) if r < k_len]))
        for r in ticks:
            tx = to_px_x(r - 0.5)
            p.drawLine(QPointF(tx, pad_t + plot_h), QPointF(tx, pad_t + plot_h + 4))
            p.drawText(QRectF(tx - 16, pad_t + plot_h + 5, 32, 16), Qt.AlignmentFlag.AlignCenter, f"#{r}")

        top1 = float(cum[0]) * 100.0
        top8 = float(cum[min(7, k_len - 1)]) * 100.0
        hud = f"Kept K={k_len} | Covered: {total_mass*100:.2f}% | Tail: {tail_mass*100:.2f}% | T1: {top1:.1f}%  T8: {top8:.1f}%"
        p.setPen(QColor("#dcdfe4"))
        p.drawText(QRectF(pad_l, 6, plot_w, 18), Qt.AlignmentFlag.AlignLeft | Qt.AlignmentFlag.AlignVCenter, hud)


class ShardInspectorWindow(QMainWindow):
    def __init__(self):
        super().__init__()
        self.setWindowTitle("Qwen Variable-K / 18-bit Distillation Shard Inspector")
        self.resize(WINDOW_WIDTH, WINDOW_HEIGHT)

        self.tokenizer: Tokenizer | None = None
        self.decode_cache: dict[int, str] = {}

        self.parquet_file: pq.ParquetFile | None = None
        self.is_var_k: bool = False
        self.rg_offsets: list[int] = []
        self.cur_rg_idx: int = -1
        self.table = None
        self.num_rows = 0
        self.cur_row_idx = 0

        self.cur_source = ""
        self.cur_overlap = 0
        self.cur_tokens: np.ndarray | None = None
        self.cur_counts: np.ndarray | None = None      # [N] int32
        self.cur_offsets: np.ndarray | None = None     # [N+1] int64
        self.cur_flat_ids: np.ndarray | None = None    # [M] uint32
        self.cur_flat_logits: np.ndarray | None = None # [M] float32
        self.cur_lse: np.ndarray | None = None         # [N] float32
        self.cur_next_probs: np.ndarray | None = None
        self.cur_forced_mask: np.ndarray | None = None

        self.cur_full_text = ""
        self.cur_token_spans: list[tuple[int, int]] = []
        self.selected_tok_idx = 0

        self._build_ui()
        self._bind_shortcuts()

        tok_candidates = [
            TOKENIZER_JSON,
            r"E:\LLMDatasets\qwen_distil\tokenizer.json",
            r"\\wsl.localhost\Ubuntu-24.04\home\david\models\Qwen3-8B-Base\tokenizer.json",
            r"\\wsl.localhost\Ubuntu-26.04\home\david\models\Qwen3-8B-Base\tokenizer.json",
            r"\\wsl.localhost\Ubuntu\home\david\models\Qwen3-8B-Base\tokenizer.json",
        ]
        found_tok = next((p for p in tok_candidates if os.path.isfile(p)), TOKENIZER_JSON)
        self._load_tokenizer(found_tok)
        self._scan_shards_dir(SHARDS_DIR)

    def _build_ui(self):
        root = QWidget()
        self.setCentralWidget(root)
        main_layout = QVBoxLayout(root)
        main_layout.setContentsMargins(10, 10, 10, 10)
        main_layout.setSpacing(8)

        bar = QHBoxLayout()
        bar.setSpacing(6)

        btn_dir = QPushButton("Open Dir...")
        btn_dir.clicked.connect(self._browse_dir)
        bar.addWidget(btn_dir)

        self.shard_combo = QComboBox()
        self.shard_combo.setMinimumWidth(340)
        self.shard_combo.currentTextChanged.connect(self._on_shard_changed)
        bar.addWidget(self.shard_combo, stretch=1)

        bar.addWidget(QLabel("Row:"))
        self.row_spin = QSpinBox()
        self.row_spin.setMinimum(0)
        self.row_spin.setMaximum(0)
        self.row_spin.valueChanged.connect(self._on_row_changed)
        bar.addWidget(self.row_spin)

        self.lbl_row_total = QLabel("/ 0")
        bar.addWidget(self.lbl_row_total)

        btn_prev = QPushButton("◀ Prev Row")
        btn_prev.clicked.connect(lambda: self.row_spin.setValue(max(0, self.row_spin.value() - 1)))
        bar.addWidget(btn_prev)

        btn_next = QPushButton("Next Row ▶")
        btn_next.clicked.connect(lambda: self.row_spin.setValue(min(self.num_rows - 1, self.row_spin.value() + 1)))
        bar.addWidget(btn_next)

        btn_dk = QPushButton("Next Danish Row (æ/ø/å)")
        btn_dk.clicked.connect(self._jump_next_danish_row)
        bar.addWidget(btn_dk)

        btn_tok = QPushButton("Tokenizer...")
        btn_tok.clicked.connect(self._browse_tokenizer)
        bar.addWidget(btn_tok)

        main_layout.addLayout(bar)

        self.hud_doc = QLabel("No shard loaded.")
        self.hud_doc.setObjectName("hudLabel")
        main_layout.addWidget(self.hud_doc)

        h_splitter = QSplitter(Qt.Orientation.Horizontal)
        left_v_splitter = QSplitter(Qt.Orientation.Vertical)

        text_panel = QWidget()
        text_layout = QVBoxLayout(text_panel)
        text_layout.setContentsMargins(0, 0, 0, 0)
        text_layout.setSpacing(4)
        text_layout.addWidget(QLabel("Original Text — Click any word/character to select its token:"))

        self.text_view = ClickableTextEdit()
        self.text_view.charClicked.connect(self._on_text_char_clicked)
        text_layout.addWidget(self.text_view)
        left_v_splitter.addWidget(text_panel)

        token_panel = QWidget()
        token_layout = QVBoxLayout(token_panel)
        token_layout.setContentsMargins(0, 0, 0, 0)
        token_layout.setSpacing(4)
        token_layout.addWidget(QLabel(
            "Token Boxes — Click or use [← / →]. "
            "Color = Qwen P(true next): Green >=50% | Olive >=10% | Amber >=1% | Red <1% / Forced"
        ))

        self.token_browser = QTextBrowser()
        self.token_browser.setOpenLinks(False)
        self.token_browser.anchorClicked.connect(self._on_token_box_clicked)
        token_layout.addWidget(self.token_browser)
        left_v_splitter.addWidget(token_panel)

        left_v_splitter.setSizes([380, 440])
        h_splitter.addWidget(left_v_splitter)

        right_v_splitter = QSplitter(Qt.Orientation.Vertical)

        dist_panel = QWidget()
        dist_layout = QVBoxLayout(dist_panel)
        dist_layout.setContentsMargins(0, 0, 0, 0)
        dist_layout.setSpacing(4)
        dist_layout.addWidget(QLabel("Selected Token Top-K Cumulative Coverage (Blue = CumSum | Red = Missed Tail):"))

        self.dist_widget = ProbDistributionWidget()
        dist_layout.addWidget(self.dist_widget)
        right_v_splitter.addWidget(dist_panel)

        table_panel = QWidget()
        table_layout = QVBoxLayout(table_panel)
        table_layout.setContentsMargins(0, 0, 0, 0)
        table_layout.setSpacing(4)

        self.hud_tok = QLabel("Selected Token: -")
        self.hud_tok.setObjectName("hudLabel")
        table_layout.addWidget(self.hud_tok)

        self.table_topk = QTableWidget(0, 5)
        self.table_topk.setHorizontalHeaderLabels(["Rank", "Token ID", "Decoded Token", "Logit (fp16)", "Prob %"])
        self.table_topk.setAlternatingRowColors(True)
        self.table_topk.setEditTriggers(QTableWidget.EditTrigger.NoEditTriggers)
        self.table_topk.setSelectionBehavior(QTableWidget.SelectionBehavior.SelectRows)
        self.table_topk.verticalHeader().setVisible(False)
        self.table_topk.verticalHeader().setDefaultSectionSize(22)

        hdr = self.table_topk.horizontalHeader()
        hdr.setSectionResizeMode(0, QHeaderView.ResizeMode.ResizeToContents)
        hdr.setSectionResizeMode(1, QHeaderView.ResizeMode.ResizeToContents)
        hdr.setSectionResizeMode(2, QHeaderView.ResizeMode.Stretch)
        hdr.setSectionResizeMode(3, QHeaderView.ResizeMode.ResizeToContents)
        hdr.setSectionResizeMode(4, QHeaderView.ResizeMode.ResizeToContents)

        table_layout.addWidget(self.table_topk)
        right_v_splitter.addWidget(table_panel)

        right_v_splitter.setSizes([240, 580])
        h_splitter.addWidget(right_v_splitter)

        h_splitter.setSizes([860, 660])
        main_layout.addWidget(h_splitter, stretch=1)

    def _bind_shortcuts(self):
        QShortcut(QKeySequence(Qt.Key.Key_Left), self, activated=lambda: self._step_token(-1))
        QShortcut(QKeySequence(Qt.Key.Key_Right), self, activated=lambda: self._step_token(+1))
        QShortcut(QKeySequence("Ctrl+Left"), self, activated=lambda: self.row_spin.setValue(max(0, self.row_spin.value() - 1)))
        QShortcut(QKeySequence("Ctrl+Right"), self, activated=lambda: self.row_spin.setValue(min(self.num_rows - 1, self.row_spin.value() + 1)))

    def _load_tokenizer(self, path: str):
        if os.path.isfile(path):
            try:
                self.tokenizer = Tokenizer.from_file(path)
                self.decode_cache.clear()
                self.statusBar().showMessage(f"Loaded tokenizer: {path} (vocab={self.tokenizer.get_vocab_size():,})")
            except Exception as e:
                QMessageBox.warning(self, "Tokenizer Error", f"Failed to load tokenizer:\n{path}\n\n{e}")
        else:
            self.statusBar().showMessage(f"Tokenizer not found at {path} — click 'Tokenizer...' to select tokenizer.json")

    def _decode_id(self, tid: int) -> str:
        if tid in self.decode_cache:
            return self.decode_cache[tid]
        s = str(tid) if self.tokenizer is None else self.tokenizer.decode([tid], skip_special_tokens=False)
        self.decode_cache[tid] = s
        return s

    def _get_token_slice(self, i: int):
        s = int(self.cur_offsets[i])
        e = int(self.cur_offsets[i + 1])
        return self.cur_flat_ids[s:e], self.cur_flat_logits[s:e]

    def _build_original_text_and_spans(self):
        if self.cur_tokens is None:
            self.cur_full_text = ""
            self.cur_token_spans = []
            return

        n_show = min(len(self.cur_tokens), MAX_RENDER_TOKENS)
        parts: list[str] = []
        spans: list[tuple[int, int]] = [(0, 0)] * n_show
        pos = 0
        i = 0

        while i < n_show:
            tid = int(self.cur_tokens[i])
            piece = self._decode_id(tid)

            if piece.startswith("<|") and piece.endswith("|>"):
                spans[i] = (pos, pos)
                i += 1
                continue

            if "\ufffd" in piece and self.tokenizer is not None:
                group_ids = [tid]
                j = i + 1
                decoded = piece
                while j < n_show and len(group_ids) < 4:
                    group_ids.append(int(self.cur_tokens[j]))
                    cand = self.tokenizer.decode(group_ids, skip_special_tokens=False)
                    j += 1
                    if "\ufffd" not in cand:
                        decoded = cand
                        break
                decoded = decoded.replace("\r", "")
                start, end = pos, pos + len(decoded)
                parts.append(decoded)
                for k in range(i, j):
                    spans[k] = (start, end)
                pos = end
                i = j
            else:
                clean = piece.replace("\r", "")
                start, end = pos, pos + len(clean)
                parts.append(clean)
                spans[i] = (start, end)
                pos = end
                i += 1

        self.cur_full_text = "".join(parts)
        self.cur_token_spans = spans
        self.text_view.setPlainText(self.cur_full_text)

    def _highlight_text_selection(self, scroll_to: bool):
        if not self.cur_token_spans or self.selected_tok_idx >= len(self.cur_token_spans):
            self.text_view.setExtraSelections([])
            return

        start, end = self.cur_token_spans[self.selected_tok_idx]
        cursor = self.text_view.textCursor()
        cursor.setPosition(start)
        if end > start:
            cursor.setPosition(end, QTextCursor.MoveMode.KeepAnchor)

        sel = QTextEdit.ExtraSelection()
        fmt = QTextCharFormat()
        fmt.setBackground(QColor("#2b5b84"))
        fmt.setForeground(QColor("#ffffff"))
        sel.format = fmt
        sel.cursor = cursor
        self.text_view.setExtraSelections([sel])

        if scroll_to:
            scroll_cur = self.text_view.textCursor()
            scroll_cur.setPosition(start)
            self.text_view.setTextCursor(scroll_cur)
            self.text_view.ensureCursorVisible()

    def _update_distribution_chart(self):
        if self.cur_tokens is None or self.cur_flat_logits is None:
            self.dist_widget.set_token_probs(np.array([]))
            return

        i = self.selected_tok_idx
        ids_k, logits_k = self._get_token_slice(i)
        probs_k = np.exp(logits_k - self.cur_lse[i])

        true_rank = -1
        is_forced = False
        if i + 1 < len(self.cur_tokens):
            next_tid = self.cur_tokens[i + 1]
            hits = np.where(ids_k == next_tid)[0]
            if len(hits) > 0:
                true_rank = int(hits[0])
                is_forced = bool(self.cur_forced_mask[i]) and (true_rank == len(ids_k) - 1)

        self.dist_widget.set_token_probs(probs_k, true_rank=true_rank, is_forced=is_forced)

    def _browse_dir(self):
        start_d = SHARDS_DIR if os.path.isdir(SHARDS_DIR) else r"E:\LLMDatasets\qwen_distil"
        d = QFileDialog.getExistingDirectory(self, "Select Top-K Parquet Shards Directory", start_d)
        if d:
            self._scan_shards_dir(d)

    def _browse_tokenizer(self):
        start_dir = os.path.dirname(TOKENIZER_JSON) if os.path.exists(os.path.dirname(TOKENIZER_JSON)) else SHARDS_DIR
        f, _ = QFileDialog.getOpenFileName(self, "Select Qwen tokenizer.json", start_dir, "JSON (*.json)")
        if f:
            self._load_tokenizer(f)
            if self.cur_tokens is not None:
                self._build_original_text_and_spans()
                self._highlight_text_selection(scroll_to=True)
                self._render_token_boxes(scroll_to=True)
                self._render_topk_table()

    def _scan_shards_dir(self, directory: str):
        self.shard_combo.blockSignals(True)
        self.shard_combo.clear()
        if os.path.isdir(directory):
            files = sorted(glob.glob(os.path.join(directory, "*.parquet")))
            for fp in files:
                self.shard_combo.addItem(os.path.basename(fp), fp)
        self.shard_combo.blockSignals(False)
        if self.shard_combo.count() > 0:
            self._on_shard_changed(self.shard_combo.currentText())

    def _on_shard_changed(self, _text: str):
        fpath = self.shard_combo.currentData()
        if not fpath or not os.path.isfile(fpath):
            return
        try:
            self.parquet_file = pq.ParquetFile(fpath)
            self.is_var_k = "topk_counts" in self.parquet_file.schema_arrow.names
            self.num_rows = self.parquet_file.metadata.num_rows
            self.rg_offsets = []
            acc = 0
            for rg_i in range(self.parquet_file.num_row_groups):
                self.rg_offsets.append(acc)
                acc += self.parquet_file.metadata.row_group(rg_i).num_rows

            self.cur_rg_idx = -1
            self.table = None

            self.row_spin.blockSignals(True)
            self.row_spin.setMaximum(max(0, self.num_rows - 1))
            self.row_spin.setValue(0)
            self.row_spin.blockSignals(False)
            fmt_tag = "Var-K 18b" if self.is_var_k else "Fixed-64 32b"
            self.lbl_row_total.setText(f"/ {max(0, self.num_rows - 1):,} ({self.num_rows:,} docs | {fmt_tag})")
            if self.num_rows > 0:
                self._load_row(0)
        except Exception as e:
            QMessageBox.critical(self, "Parquet Read Error", f"Could not open {fpath}:\n{e}")

    def _ensure_row_group_loaded(self, global_row_idx: int) -> int:
        rg_idx = int(np.searchsorted(self.rg_offsets, global_row_idx, side="right")) - 1
        if rg_idx != self.cur_rg_idx:
            self.table = self.parquet_file.read_row_group(rg_idx)
            self.cur_rg_idx = rg_idx
        return global_row_idx - self.rg_offsets[rg_idx]

    def _on_row_changed(self, idx: int):
        if self.parquet_file is not None and 0 <= idx < self.num_rows:
            self._load_row(idx)

    def _load_row(self, row_idx: int):
        self.cur_row_idx = row_idx
        local_idx = self._ensure_row_group_loaded(row_idx)

        self.cur_source = str(self.table["source"][local_idx].as_py())
        n_tok = int(self.table["num_tokens"][local_idx].as_py())
        self.cur_overlap = int(self.table["overlap_len"][local_idx].as_py()) if "overlap_len" in self.table.column_names else 0

        qtok_bytes = self.table["qwen_tokens"][local_idx].as_py()
        ids_bytes = self.table["topk_ids"][local_idx].as_py()
        log_bytes = self.table["topk_logits"][local_idx].as_py()
        lse_bytes = self.table["logsumexp"][local_idx].as_py()

        if self.is_var_k:
            cnt_bytes = self.table["topk_counts"][local_idx].as_py()
            self.cur_counts = np.frombuffer(cnt_bytes, dtype=np.uint8).astype(np.int32)
            total_m = int(self.cur_counts.sum())
            self.cur_tokens = unpack_18bit(qtok_bytes, n_tok)
            self.cur_flat_ids = unpack_18bit(ids_bytes, total_m)
        else:
            self.cur_counts = np.full(n_tok, LEGACY_FIXED_K, dtype=np.int32)
            self.cur_tokens = np.frombuffer(qtok_bytes, dtype=np.uint32).copy()
            self.cur_flat_ids = np.frombuffer(ids_bytes, dtype=np.uint32).copy()

        self.cur_offsets = np.zeros(n_tok + 1, dtype=np.int64)
        np.cumsum(self.cur_counts, out=self.cur_offsets[1:])
        self.cur_flat_logits = np.frombuffer(log_bytes, dtype=np.float16).astype(np.float32)
        self.cur_lse = np.frombuffer(lse_bytes, dtype=np.float32).copy()

        next_probs = np.zeros(n_tok, dtype=np.float32)
        forced_mask = np.zeros(n_tok, dtype=np.bool_)
        mass_sum = 0.0

        for i in range(n_tok):
            ids_k, log_k = self._get_token_slice(i)
            probs_k = np.exp(log_k - self.cur_lse[i])
            mass_sum += float(np.sum(probs_k))
            if i + 1 < n_tok:
                y_true = self.cur_tokens[i + 1]
                hits = np.where(ids_k == y_true)[0]
                if len(hits) > 0:
                    rank = int(hits[0])
                    next_probs[i] = float(probs_k[rank])
                    if rank == len(ids_k) - 1 and len(ids_k) >= 2 and log_k[rank] < log_k[rank - 1]:
                        forced_mask[i] = True

        self.cur_next_probs = next_probs
        self.cur_forced_mask = forced_mask
        self.selected_tok_idx = 0

        avg_mass = (mass_sum / max(1, n_tok)) * 100.0
        avg_k = float(np.mean(self.cur_counts))
        forced_cnt = int(np.sum(forced_mask))
        forced_pct = 100.0 * forced_cnt / max(1, n_tok - 1)

        self.hud_doc.setText(
            f"Row {row_idx:,} (RG {self.cur_rg_idx}) | Src: {self.cur_source} | Toks: {n_tok:,} (Overlap: {self.cur_overlap}) | "
            f"Avg K: {avg_k:.1f} | Avg Mass: {avg_mass:.2f}% | Forced: {forced_cnt} ({forced_pct:.2f}%)"
        )

        self._build_original_text_and_spans()
        self._highlight_text_selection(scroll_to=True)
        self._render_token_boxes(scroll_to=False)
        self.token_browser.verticalScrollBar().setValue(0)
        self._update_distribution_chart()
        self._render_topk_table()

    def _render_token_boxes(self, scroll_to: bool):
        if self.cur_tokens is None:
            return

        tok_scroll = self.token_browser.verticalScrollBar().value()
        n_show = min(len(self.cur_tokens), MAX_RENDER_TOKENS)

        box_parts = ['<div style="line-height: 2.0;">']
        for i in range(n_show):
            tid = int(self.cur_tokens[i])
            raw_str = self._decode_id(tid)
            is_sel = (i == self.selected_tok_idx)

            box_str = html.escape(format_token_box(raw_str))
            if not box_str:
                box_str = str(tid)

            bg = prob_to_bg_hex(float(self.cur_next_probs[i]), bool(self.cur_forced_mask[i]), is_sel)
            fg = "#ffffff" if is_sel else "#e6e9ef"
            weight = "font-weight:bold;" if is_sel else ""

            box_parts.append(
                f'<a name="b_{i}" href="tok:{i}" style="text-decoration:none; color:{fg}; '
                f'background-color:{bg}; {weight}">&nbsp;{box_str}&nbsp;</a> '
            )

        if len(self.cur_tokens) > MAX_RENDER_TOKENS:
            box_parts.append(f"<br><br><i>... truncated at {MAX_RENDER_TOKENS:,} tokens ...</i>")
        box_parts.append("</div>")

        self.token_browser.setHtml("".join(box_parts))
        if scroll_to:
            self.token_browser.scrollToAnchor(f"b_{self.selected_tok_idx}")
        else:
            self.token_browser.verticalScrollBar().setValue(tok_scroll)

    def _render_topk_table(self):
        if self.cur_tokens is None:
            return

        i = self.selected_tok_idx
        cur_tid = int(self.cur_tokens[i])
        cur_str = format_token_table(self._decode_id(cur_tid))
        next_tid = int(self.cur_tokens[i + 1]) if i + 1 < len(self.cur_tokens) else -1
        next_str = format_token_table(self._decode_id(next_tid)) if next_tid >= 0 else "END"

        ids, logits = self._get_token_slice(i)
        lse = float(self.cur_lse[i])
        probs = np.exp(logits - lse)
        k_len = len(ids)

        mass_pct = float(np.sum(probs)) * 100.0
        tail_pct = max(0.0, 100.0 - mass_pct)

        self.hud_tok.setText(
            f"Pos {i} | Cur: [{cur_tid}] '{cur_str}'  ->  True Next: '{next_str}'\n"
            f"Kept K={k_len} | LSE: {lse:.4f} | Covered Mass: {mass_pct:.2f}% | Tail Mass: {tail_pct:.2f}%"
        )

        self.table_topk.setRowCount(k_len)
        for k in range(k_len):
            cid = int(ids[k])
            cz = float(logits[k])
            cp = float(probs[k]) * 100.0
            cstr = format_token_table(self._decode_id(cid))

            is_true = (cid == next_tid)
            is_forced_row = is_true and (k == k_len - 1) and bool(self.cur_forced_mask[i])

            rank_txt = f"*{k + 1} (forced)" if is_forced_row else (f"*{k + 1}" if is_true else f"{k + 1}")
            row_items = [
                QTableWidgetItem(rank_txt),
                QTableWidgetItem(str(cid)),
                QTableWidgetItem(cstr),
                QTableWidgetItem(f"{cz:.3f}"),
                QTableWidgetItem(f"{cp:.3f}%"),
            ]
            row_items[0].setTextAlignment(Qt.AlignmentFlag.AlignRight | Qt.AlignmentFlag.AlignVCenter)
            row_items[1].setTextAlignment(Qt.AlignmentFlag.AlignRight | Qt.AlignmentFlag.AlignVCenter)
            row_items[3].setTextAlignment(Qt.AlignmentFlag.AlignRight | Qt.AlignmentFlag.AlignVCenter)
            row_items[4].setTextAlignment(Qt.AlignmentFlag.AlignRight | Qt.AlignmentFlag.AlignVCenter)

            bg_color = None
            if is_forced_row:
                bg_color = QColor("#6b2b2b")
            elif is_true:
                bg_color = QColor("#1f4d2e")

            for col, item in enumerate(row_items):
                if bg_color is not None:
                    item.setBackground(bg_color)
                    font = item.font()
                    font.setBold(True)
                    item.setFont(font)
                self.table_topk.setItem(k, col, item)

    def _on_text_char_clicked(self, char_pos: int):
        if not self.cur_token_spans:
            return
        for idx, (start, end) in enumerate(self.cur_token_spans):
            if start <= char_pos < end:
                self.selected_tok_idx = idx
                self._highlight_text_selection(scroll_to=False)
                self._render_token_boxes(scroll_to=True)
                self._update_distribution_chart()
                self._render_topk_table()
                return

    def _on_token_box_clicked(self, url: QUrl):
        if url.scheme() == "tok":
            idx = int(url.path())
            if self.cur_tokens is not None and 0 <= idx < len(self.cur_tokens):
                self.selected_tok_idx = idx
                self._highlight_text_selection(scroll_to=True)
                self._render_token_boxes(scroll_to=False)
                self._update_distribution_chart()
                self._render_topk_table()

    def _step_token(self, delta: int):
        if self.cur_tokens is None:
            return
        nxt = max(0, min(len(self.cur_tokens) - 1, self.selected_tok_idx + delta))
        if nxt != self.selected_tok_idx:
            self.selected_tok_idx = nxt
            self._highlight_text_selection(scroll_to=True)
            self._render_token_boxes(scroll_to=True)
            self._update_distribution_chart()
            self._render_topk_table()

    def _jump_next_danish_row(self):
        if self.parquet_file is None or self.num_rows == 0:
            return

        start_global = self.cur_row_idx + 1
        if start_global >= self.num_rows:
            self.statusBar().showMessage("Already at the last row in this shard.")
            return

        start_rg = int(np.searchsorted(self.rg_offsets, start_global, side="right")) - 1

        for rg_i in range(start_rg, self.parquet_file.num_row_groups):
            rg_base = self.rg_offsets[rg_i]
            local_start = max(0, start_global - rg_base)

            src_col = self.parquet_file.read_row_group(rg_i, columns=["source"]).column("source").to_pylist()
            for local_i in range(local_start, len(src_col)):
                src = str(src_col[local_i]).lower()
                if "dynaword" in src or "ebib" in src or "danish" in src:
                    self.row_spin.setValue(rg_base + local_i)
                    return

            if self.tokenizer is not None:
                cols = ["qwen_tokens", "num_tokens"] if self.is_var_k else ["qwen_tokens"]
                rg_tbl = self.parquet_file.read_row_group(rg_i, columns=cols)
                tok_col = rg_tbl.column("qwen_tokens")
                ntok_col = rg_tbl.column("num_tokens") if self.is_var_k else None
                for local_i in range(local_start, len(tok_col)):
                    raw_b = tok_col[local_i].as_py()
                    if self.is_var_k:
                        toks = unpack_18bit(raw_b, int(ntok_col[local_i].as_py()))[:200]
                    else:
                        toks = np.frombuffer(raw_b, dtype=np.uint32)[:200]
                    sample_txt = self.tokenizer.decode(toks.tolist(), skip_special_tokens=True)
                    if any(ch in sample_txt for ch in ("æ", "ø", "å", "Æ", "Ø", "Å")):
                        self.row_spin.setValue(rg_base + local_i)
                        return

        self.statusBar().showMessage("No further Danish rows found in this shard.")


if __name__ == "__main__":
    app = QApplication(sys.argv)
    app.setStyle("Fusion")
    app.setStyleSheet(DARK_STYLESHEET)
    win = ShardInspectorWindow()
    win.show()
    sys.exit(app.exec())