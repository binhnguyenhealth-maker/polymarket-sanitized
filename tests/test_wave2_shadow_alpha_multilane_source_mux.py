import json
from pathlib import Path

import wave2_shadow_alpha_multilane_source_mux as mux


def _append(path: Path, rows):
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open('a', encoding='utf-8') as f:
        for row in rows:
            f.write(json.dumps(row) + '\n')


def test_mux_appends_each_input_once_and_tracks_offsets(tmp_path):
    a = tmp_path / 'btc.jsonl'
    b = tmp_path / 'eth.jsonl'
    out = tmp_path / 'source.jsonl'
    cur = tmp_path / 'cursor.json'
    status = tmp_path / 'status.json'
    _append(a, [{'market_id': '1', 'source_asset': 'btc'}])
    _append(b, [{'market_id': '2', 'source_asset': 'eth'}])

    first = mux.run_once(inputs=[a, b], output=out, cursor_path=cur, status_path=status)
    second = mux.run_once(inputs=[a, b], output=out, cursor_path=cur, status_path=status)

    rows = [json.loads(x) for x in out.read_text().splitlines()]
    assert first['rows_appended_this_run'] == 2
    assert second['rows_appended_this_run'] == 0
    assert [r['market_id'] for r in rows] == ['1', '2']
    assert rows[0]['v03_mux_input_path'] == a.as_posix()
    assert json.loads(cur.read_text())['output'] == out.as_posix()


def test_mux_picks_up_later_appends_only(tmp_path):
    a = tmp_path / 'btc.jsonl'
    out = tmp_path / 'source.jsonl'
    cur = tmp_path / 'cursor.json'
    status = tmp_path / 'status.json'
    _append(a, [{'market_id': '1'}])
    mux.run_once(inputs=[a], output=out, cursor_path=cur, status_path=status)
    _append(a, [{'market_id': '2'}])

    res = mux.run_once(inputs=[a], output=out, cursor_path=cur, status_path=status)

    rows = [json.loads(x) for x in out.read_text().splitlines()]
    assert res['rows_appended_this_run'] == 1
    assert [r['market_id'] for r in rows] == ['1', '2']
