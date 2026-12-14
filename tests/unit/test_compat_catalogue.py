from itertools import product

from tests.compat.catalogue import AREAS, CASES, NOT_COVERED, REQUIREMENTS, SCENARIOS
from tests.compat.runner import RUNNERS


def test_case_ids_unique_and_fields_valid():
    ids = [case['id'] for case in CASES]
    assert len(ids) == len(set(ids))
    for case in CASES:
        assert case['area'] in AREAS and case['scenario'] in SCENARIOS
        assert case['title'] and case['steps'] and case['observe']
        assert case['requires'] and set(case['requires']) <= set(REQUIREMENTS)
        assert set(case['needs']) <= {'docker', 'amqp', 'rtsp'}


def test_every_reviewer_requirement_traces_to_a_case():
    covered = {tag for case in CASES for tag in case['requires']}
    assert covered == set(REQUIREMENTS)


def test_images_videos_streams_cover_normal_failure_interrupt():
    seen = {(case['area'], case['scenario']) for case in CASES}
    for pair in product(('image', 'video', 'stream'), SCENARIOS):
        assert pair in seen, pair


def test_all_140_analyst_candidates_merged_exactly_once():
    merged = [cid for item in CASES + NOT_COVERED for cid in item['merged_from']]
    assert len(merged) == len(set(merged)) == 140


def test_not_covered_items_state_reasons():
    for item in NOT_COVERED:
        assert item['id'].startswith('NC-') and item['title'] and len(item['reason']) > 10 and item['merged_from']


def test_each_case_has_a_runner_and_no_runner_is_orphaned():
    assert set(RUNNERS) == {case['id'] for case in CASES}


def test_black_box_modules_do_not_import_service_code():
    from pathlib import Path
    root = Path(__file__).resolve().parents[1] / 'compat'
    for path in root.glob('*.py'):
        text = path.read_text(encoding='utf-8')
        assert 'import vision_shield' not in text and 'from vision_shield' not in text, path.name
