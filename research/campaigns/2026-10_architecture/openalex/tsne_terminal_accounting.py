"""Decode the legacy 50-step worker's saved count using its post-update stdout."""
import re

START = re.compile(r'^===> Running optimization with exaggeration=([0-9.]+), lr=([0-9.]+) for ([0-9]+) iterations\.\.\.$')
FINISH = re.compile(r'^Iteration\s+50, KL divergence\s+\S+, 50 iterations in ([0-9.]+) sec$')


def decode_saved_count(log_text, reported):
    if not isinstance(reported, int) or isinstance(reported, bool) or reported < 0:
        raise ValueError('Invalid saved count')
    calls = []
    for line in log_text.splitlines():
        start, finish = START.fullmatch(line), FINISH.fullmatch(line)
        if start:
            if calls and not calls[-1]['completed50']:
                raise ValueError('Multiple attempts or an incomplete interior call')
            if int(start[3]) != 50:
                raise ValueError('Not the legacy50-step loop')
            calls.append({'exaggeration': float(start[1]), 'learning_rate_printed': float(start[2]),
                          'completed50': False})
        elif finish:
            if not calls or calls[-1]['completed50']:
                raise ValueError('Unmatched or duplicated completed block')
            calls[-1].update(completed50=True, seconds=float(finish[1]))
        elif line.startswith('Iteration'):
            raise ValueError('Unrecognized optimization completion record')
    if not calls:
        raise ValueError('Missing verbose optimization log')
    full = sum(row['completed50'] for row in calls)
    gap = reported-50*full
    if reported % 50 == 0 and gap <= 0:
        # The last atomic checkpoint may predate work printed before a hard stop.
        actual = reported
        mode = 'completed_block_checkpoint'
    elif not calls[-1]['completed50'] and gap in range(5, 51, 5):
        # Callback ran before the reported update; the old worker recorded its index.
        actual = reported-1
        mode = 'interrupted_callback_before_update'
    else:
        raise ValueError('Saved count and ordered optimization log are inconsistent')
    return {'saved_reported_iterations': reported, 'actual_completed_updates': actual,
        'correction': actual-reported, 'accounting': mode,
        'full50_blocks_logged': full, 'calls_started': len(calls),
        'later_full_blocks_not_in_checkpoint': max(0, full-reported//50), 'calls': calls}
