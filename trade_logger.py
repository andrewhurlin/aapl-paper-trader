import csv
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Dict, List, Optional

import config

FIELDS = [
    "trade_id",
    "logged_at_utc",
    "mode",
    "session_date",
    "symbol",
    "side",
    "shares",
    "signal_time",
    "entry_time",
    "exit_time",
    "bars_held",
    "exit_reason",
    "entry_price",
    "exit_price",
    "gross_pnl",
    "costs",
    "slippage",
    "net_pnl",
    "balance_before",
    "balance_after",
    "drawdown_pct",
    "ema7",
    "atr20",
    "ema_dist",
    "streak",
    "threshold",
    "order_id",
]


def reset_log(log_file: str | Path = config.BACKTEST_LOG_FILE) -> None:
    """Clear and initialize a fresh CSV trade log with headers."""
    path = Path(log_file)
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=FIELDS)
        writer.writeheader()


def _existing_trade_ids(path: Path) -> set[str]:
    if not path.exists() or path.stat().st_size == 0:
        return set()
    with path.open("r", newline="", encoding="utf-8") as f:
        reader = csv.DictReader(f)
        return {row["trade_id"] for row in reader if row.get("trade_id")}


def log_trade(
    trade_data: Dict[str, Any],
    log_file: str | Path = config.PAPER_LOG_FILE,
    deduplicate: bool = True,
) -> bool:
    """Append a single completed trade to CSV. Returns False if duplicate trade_id skipped."""
    path = Path(log_file)
    path.parent.mkdir(parents=True, exist_ok=True)

    trade_id = str(trade_data.get("trade_id", "")).strip()
    if deduplicate and trade_id and trade_id in _existing_trade_ids(path):
        return False

    file_has_content = path.exists() and path.stat().st_size > 0
    row = {field: trade_data.get(field, "") for field in FIELDS}
    row["logged_at_utc"] = datetime.now(timezone.utc).isoformat()

    with path.open("a", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=FIELDS)
        if not file_has_content:
            writer.writeheader()
        writer.writerow(row)

    return True


def load_trades(log_file: str | Path = config.PAPER_LOG_FILE) -> List[Dict[str, str]]:
    """Read all logged trade rows from CSV."""
    path = Path(log_file)
    if not path.exists() or path.stat().st_size == 0:
        return []
    with path.open("r", newline="", encoding="utf-8") as f:
        return list(csv.DictReader(f))


def get_total_pnl(log_file: str | Path = config.PAPER_LOG_FILE) -> float:
    """Sum net_pnl across all logged trades."""
    rows = load_trades(log_file)
    total = 0.0
    for row in rows:
        val = row.get("net_pnl")
        if val not in (None, ""):
            total += float(val)
    return round(total, 4)


def calculate_performance_stats(
    log_file: str | Path = config.BACKTEST_LOG_FILE,
    starting_balance: float = config.STARTING_BALANCE,
    total_sessions: int = 0,
) -> Dict[str, Any]:
    """Compute multi-session trading metrics and peak-to-trough drawdown."""
    rows = load_trades(log_file)
    net_pnls = [float(r["net_pnl"]) for r in rows if r.get("net_pnl") not in (None, "")]
    gross_pnls = [float(r["gross_pnl"]) for r in rows if r.get("gross_pnl") not in (None, "")]
    costs_list = [float(r["costs"]) for r in rows if r.get("costs") not in (None, "")]
    slippage_list = [float(r["slippage"]) for r in rows if r.get("slippage") not in (None, "")]

    wins = [p for p in net_pnls if p > 0]
    losses = [p for p in net_pnls if p < 0]

    balance = float(starting_balance)
    peak = balance
    max_dd_dollars = 0.0
    max_dd_pct = 0.0
    consec_losses = 0
    max_consec_losses = 0

    for pnl in net_pnls:
        balance += pnl
        if balance > peak:
            peak = balance
        dd_dollars = peak - balance
        dd_pct = (dd_dollars / peak) if peak > 0 else 0.0
        if dd_dollars > max_dd_dollars:
            max_dd_dollars = dd_dollars
        if dd_pct > max_dd_pct:
            max_dd_pct = dd_pct

        if pnl < 0:
            consec_losses += 1
            max_consec_losses = max(max_consec_losses, consec_losses)
        else:
            consec_losses = 0

    total_trades = len(net_pnls)
    win_rate = (len(wins) / total_trades * 100.0) if total_trades > 0 else 0.0
    avg_win = (sum(wins) / len(wins)) if wins else 0.0
    avg_loss = (sum(losses) / len(losses)) if losses else 0.0
    gross_win = sum(wins)
    gross_loss = abs(sum(losses))
    profit_factor = (gross_win / gross_loss) if gross_loss > 0 else (float("inf") if gross_win > 0 else 0.0)
    expectancy = (sum(net_pnls) / total_trades) if total_trades > 0 else 0.0
    total_net_pnl = sum(net_pnls)
    total_return_pct = (total_net_pnl / starting_balance * 100.0) if starting_balance > 0 else 0.0

    return {
        "total_sessions": total_sessions,
        "total_trades": total_trades,
        "winning_trades": len(wins),
        "losing_trades": len(losses),
        "win_rate_pct": round(win_rate, 2),
        "total_gross_pnl": round(sum(gross_pnls), 4),
        "total_costs": round(sum(costs_list), 4),
        "total_slippage": round(sum(slippage_list), 4),
        "total_net_pnl": round(total_net_pnl, 4),
        "avg_win": round(avg_win, 4),
        "avg_loss": round(avg_loss, 4),
        "profit_factor": round(profit_factor, 4) if profit_factor != float("inf") else float("inf"),
        "expectancy": round(expectancy, 4),
        "max_consecutive_losses": max_consec_losses,
        "max_drawdown_dollars": round(max_dd_dollars, 4),
        "max_drawdown_pct": round(max_dd_pct * 100.0, 2),
        "starting_balance": round(starting_balance, 2),
        "ending_balance": round(balance, 2),
        "total_return_pct": round(total_return_pct, 2),
    }


def format_performance_report(stats: Dict[str, Any]) -> str:
    """Format performance statistics into a readable summary."""
    pf = "INF" if stats["profit_factor"] == float("inf") else f"{stats['profit_factor']:.2f}"
    return "\n".join(
        [
            "=== Strategy Performance Summary ===",
            f"Sessions Evaluated : {stats['total_sessions']}",
            f"Total Trades       : {stats['total_trades']} (Wins: {stats['winning_trades']}, Losses: {stats['losing_trades']})",
            f"Win Rate           : {stats['win_rate_pct']:.2f}%",
            f"Gross P&L          : ${stats['total_gross_pnl']:.2f}",
            f"Costs + Slippage   : ${stats['total_costs'] + stats['total_slippage']:.2f}",
            f"Net P&L            : ${stats['total_net_pnl']:.2f} ({stats['total_return_pct']:+.2f}%)",
            f"Avg Win / Avg Loss : ${stats['avg_win']:.2f} / ${stats['avg_loss']:.2f}",
            f"Profit Factor      : {pf}",
            f"Expectancy / Trade : ${stats['expectancy']:.4f}",
            f"Max Consec. Losses : {stats['max_consecutive_losses']}",
            f"Max Drawdown       : ${stats['max_drawdown_dollars']:.2f} ({stats['max_drawdown_pct']:.2f}%)",
            f"Ending Balance     : ${stats['ending_balance']:.2f} (Start: ${stats['starting_balance']:.2f})",
        ]
    )
