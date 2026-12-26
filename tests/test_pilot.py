import numpy as np
import pytest

from reranker_pilot.pilot import Simulation, always, by_family, mean_and_worst, pilot, simulate
from reranker_pilot.scores import compare


@pytest.fixture(scope="module")
def simulation() -> Simulation:
    return Simulation(compare("quora"))


def test_a_large_pilot_avoids_the_collection_where_selection_fails(simulation):
    order = np.arange(simulation.size)
    assert pilot(simulation.size)(simulation, order).pipeline == "CE"


def test_the_pilot_pays_for_its_labels(simulation):
    choice = pilot(20)(simulation, np.arange(simulation.size))
    assert choice.queries == 20
    assert 20 * 10 <= choice.judgements <= 20 * 30


def test_a_price_on_the_cross_encoder_changes_the_choice(simulation):
    order = np.arange(simulation.size)
    price = {"CE": 1.0, "Selection": 0.0, "Sum": 1.0}
    assert pilot(20, penalty=price)(simulation, order).pipeline == "Selection"


def test_shortfall_of_the_better_ranker_is_zero(simulation):
    assert simulation.shortfall("CE", np.arange(simulation.size)) == 0


def test_the_simulation_depends_only_on_its_seed(simulation):
    policies = {"pilot": pilot(20), "CE always": always("CE")}
    first, second = (simulate(simulation, policies, np.random.default_rng(3), draws=20) for _ in range(2))
    assert first == second


def test_bright_domains_count_as_one_collection():
    per_collection = {"bright-biology": 0.1, "bright-robotics": 0.3, "nq": 0.5}
    assert by_family(per_collection) == {"bright": pytest.approx(0.2), "nq": 0.5}
    assert mean_and_worst({"bright": 0.2, "nq": 0.5})["worst_collection"] == "nq"
