"""Static memory budget: predict flash and SRAM before touching the compiler."""

from __future__ import annotations

from dataclasses import asdict, dataclass

from ..boards import Board
from ..quant.quantize import QuantizedModel


class BudgetError(RuntimeError):
    """The model cannot fit the target board; export must stop."""


@dataclass
class Budget:
    model: str
    board: str
    weights_bytes: int
    flash_estimate: int
    flash_app_max: int
    sram_working: int
    sram_budget: int
    fits_flash: bool
    fits_sram: bool

    @property
    def fits(self) -> bool:
        return self.fits_flash and self.fits_sram

    def to_dict(self) -> dict:
        return asdict(self) | {"fits": self.fits}


# Static buffers allocated by firmware/common/tinylm_infer.c:
#   x, hidden, q/k/v/context, the FFN hidden row, the per-query score buffers,
#   the logits and the layer pointer table.
_BUFFER_EXTRAS = 100


def estimate(model: QuantizedModel, board: Board) -> Budget:
    meta = model.meta
    ctx = int(meta["ctx"])
    dim = int(meta["d_model"])
    vocab = int(meta["vocab_size"])
    weights = model.weight_bytes()
    # Int8 weights plus the int32 biases (4 B each) and the multiplier tables.
    bias_bytes = sum(value.size for value in model.biases.values()) * 4
    tables = 64 * 4
    flash = weights + bias_bytes + tables + 4096  # 4 KB allowance for the kernel itself
    if meta["kind"] == "mlp":
        sram = 2 * ctx * dim + dim + 3 * vocab + _BUFFER_EXTRAS
    else:
        # x, hidden, q, k, v, context, ffn hidden, scores, exp table, logits,
        # plus the per-layer pointer table (~80 B each)
        sram = (
            6 * ctx * dim
            + ctx * int(meta["d_ff"])
            + 4 * ctx
            + vocab
            + _BUFFER_EXTRAS
            + 80 * int(meta["n_layers"])
        )
    return Budget(
        model=str(meta["id"]),
        board=board.id,
        weights_bytes=weights,
        flash_estimate=flash,
        flash_app_max=board.flash_app_max,
        sram_working=sram,
        sram_budget=board.sram_model_budget,
        fits_flash=flash <= board.flash_app_max,
        fits_sram=sram <= board.sram_model_budget,
    )


def check(budget: Budget, *, allow_overflow: bool = False) -> Budget:
    if budget.fits_flash or allow_overflow:
        pass
    else:
        raise BudgetError(
            f"{budget.model}: {budget.flash_estimate} B of flash exceeds the "
            f"{budget.flash_app_max} B application window of {budget.board}"
        )
    if not budget.fits_sram and not allow_overflow:
        raise BudgetError(
            f"{budget.model}: {budget.sram_working} B of working SRAM exceeds the "
            f"{budget.sram_budget} B model budget of {budget.board}; pass "
            "--allow-overflow to export anyway and record the measured limit"
        )
    return budget
