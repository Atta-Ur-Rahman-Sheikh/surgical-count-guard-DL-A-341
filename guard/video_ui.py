"""Compact, read-only video inventory. Only trusted labels and escaped text enter HTML."""
from html import escape
from guard.data import NAMES


def title(name):
    return escape(name.replace("_", " ").capitalize())


def inventory_html(review, tracks, running):
    ready = bool(review.initial)
    first = sum(review.initial.values()) if ready else "–"
    now = sum(review.current.values())
    rows = []
    for name in NAMES:
        count = review.current.get(name, 0)
        delta = review.differences.get(name, 0)
        style = 'short' if delta<0 else 'surplus' if delta else ''
        ids = " ".join(f"#{t['track']}" for t in tracks if t['inventory_label']==name)
        flag = " ?" if name in review.uncertain or name in review.pending else ""
        rows.append(f'<tr class="{style}"><td>{title(name)}{flag}<small>{ids}</small></td>'
                    f'<td>{review.initial.get(name,"–")}</td><td>{count}</td>'
                    f'<td>{format(delta,"+d") if delta else "·"}</td></tr>')
    label = f"✓ Initial count locked at frame {review.baseline_frame}" if ready else "Waiting for a steady view"
    return (f'<section class="cg-auto"><div class="cg-line"><strong>Table inventory</strong>'
            f'<span>{"Live" if running else "Stopped"}</span></div>'
            f'<div class="cg-totals"><div>Initial <b>{first}</b></div>'
            f'<div>{"Current" if ready else "Tracking"} <b>{now}</b></div>'
            f'<div>Review <b>{sum(review.uncertain.values())}</b></div></div>'
            f'<small>{label}</small><table><thead><tr><th>Instrument / ID</th>'
            f'<th>Start</th><th>Now</th><th>Δ</th></tr></thead>'
            f'<tbody>{"".join(rows)}</tbody></table></section>')


def alert_html(r, running, incomplete=False):
    issues = []
    for k,delta in r.differences.items():
        issues.append(f'{abs(delta)} {"missing" if delta<0 else "extra"} · {title(k)}')
    notes = [escape(r.warning)] if r.warning else []
    if running and not r.initial:
        notes = ["Keep instruments still and the full table visible until the count locks."]
    if r.held:
        notes.append(f"{r.held} temporarily held")
    if r.weak:
        notes.append(f"{r.weak} weak")
    if r.conflicts:
        notes.append(f"{r.conflicts} class conflicts")
    if r.pending:
        notes.append("Pending changes in " + ", ".join(title(k) for k in r.pending))
    if incomplete:
        heading = "Incomplete recording · recount required" if issues else "Incomplete review"
        tone = "red" if issues else "gold"
        notes.append("Only the processed frames are included.")
    elif issues:
        heading = "Count discrepancy" if running else "Final discrepancy · recount required"
        tone = "red"
    elif notes or not r.initial:
        heading = "Review required" if r.initial else ("Waiting for a steady view…" if running else "No initial count")
        tone = "gold"
    else:
        heading = "✓ Initial count locked · Estimates match" if running else "Final estimates match"
        tone = "neutral"
    if not running:
        notes.append("Verify manually before closing the session.")
    message = " · ".join(issues+notes)
    return f'<div class="cg-notice {tone}" role="status"><strong>{heading}</strong>{message}</div>'


def recent_html(events):
    if not events:
        return '<div class="cg-log">No estimated movements yet.</div>'
    lines = []
    for e in reversed(events[-5:]):
        lines.append(f'<div><span>Frame {e["frame"]}</span><b>{e["event"]}</b>'
                     f'<span>{e["quantity"]} × {title(e["instrument"])}</span></div>')
    return '<div class="cg-log">'+"".join(lines)+'</div>'
