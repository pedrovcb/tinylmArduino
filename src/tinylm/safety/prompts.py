"""Interactive confirmations for the hardware path (S4/S7).

Questions are in Portuguese because the two people who actually plug a board in
are the author and the professor; the answers are recorded in the run manifest
with English keys.
"""

from __future__ import annotations

import sys

YES = {"s", "sim", "y", "yes"}


def interactive() -> bool:
    return sys.stdin is not None and sys.stdin.isatty()


def ask_yes_no(question: str, default: bool = False) -> bool:
    if not interactive():
        return default
    suffix = "[S/n]" if default else "[s/N]"
    try:
        answer = input(f"{question} {suffix} ").strip().lower()
    except EOFError:  # pragma: no cover - non-interactive fallback
        return default
    if not answer:
        return default
    return answer in YES


def confirm_power_and_wiring() -> bool:
    print("\nAntes de gravar, confirme:")
    print("  1) a placa está ligada só pelo cabo USB (sem fonte externa);")
    print("  2) não há shield, fio, sensor ou motor nos pinos;")
    print("  3) a IDE e o monitor serial estão fechados.")
    return ask_yes_no("Continuar?", default=False)


def confirm_no_backup(model_name: str) -> bool:
    print(f"\nO {model_name} não permite ler o firmware original de volta.")
    print("Isso significa que o sketch que está na placa hoje não pode ser salvo")
    print("e restaurado automaticamente por este repositório.")
    return ask_yes_no("Você tem uma cópia do sketch original e aceita prosseguir?", default=False)
