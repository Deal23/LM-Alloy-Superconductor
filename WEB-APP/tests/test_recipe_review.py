"""The browser needs the recipe's frozen masses, including nominally absent elements."""
from flask import Flask

from app.api.recipes import recipes_bp
from utils.recipe_masses import MOLAR_MASS


def test_weighing_response_carries_only_this_plans_molar_masses(tmp_path):
    app = Flask(__name__)
    app.config.update(TESTING=True, PROJECT_ROOT=str(tmp_path))
    app.register_blueprint(recipes_bp)
    result = app.test_client().post('/api/recipes/plan', json={
        'basis': 'at', 'fixed_component': {'element': 'Ga', 'mass_g': 2},
        'components': [{'element': 'Ga', 'percent': 100}, {'element': 'In', 'percent': 0}],
    })
    assert result.status_code == 200
    plan = result.get_json()
    assert plan['model'] is None
    assert plan['molar_masses_g_mol'] == {e: MOLAR_MASS[e] for e in ('Ga', 'In')}
    assert plan['rows'][0]['components'][1]['mass_g'] == 0
