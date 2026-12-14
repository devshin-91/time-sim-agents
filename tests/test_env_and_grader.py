import pytest

from src.deadline_sample import (
    STATES_42,
    DeadlineSampleInstance,
    evaluate_decision,
    make_deadline_sample_instance,
    solve_bayes_optimal,
)
from src.env import Action, DilatedKitchen, FaultyKitchenWorldModel
from src.grader import grade_kitchen_episode
from src.guard import assert_not_noop_baseline


def test_dilated_kitchen_determinism_and_serving_beats_noop():
    inst = DilatedKitchen.make_instance(seed=101, difficulty=1, idx=0)
    env = DilatedKitchen()
    env.reset(inst, base_wall_s=0.0)

    # Walk (0,1)->(0,0) pantry, pick lettuce_1, walk to board (2,1), place, cut, pick, walk to serve (5,4), assemble, serve
    plan = [
        Action("MOVE", "N"),
        Action("PICK", "lettuce_1"),
        Action("MOVE", "E"),
        Action("MOVE", "E"),
        Action("MOVE", "S"),
        Action("PLACE", "lettuce_1", "board_1"),
        Action("CUT", "lettuce_1"),
        Action("PICK", "lettuce_1"),
        Action("MOVE", "E"),
        Action("MOVE", "E"),
        Action("MOVE", "E"),
        Action("MOVE", "S"),
        Action("MOVE", "S"),
        Action("MOVE", "S"),
        Action("ASSEMBLE", "ord_1"),
        Action("SERVE", "ord_1"),
    ]
    trace = []
    for a in plan:
        trace.append((env.t_sim, a.to_str()))
        env.apply(a)

    rep = env.grade()
    assert rep.served_count == 1
    assert rep.burnt_count == 0
    assert rep.score > 0.5

    sealed = grade_kitchen_episode(inst, trace)
    assert sealed.valid
    assert sealed.grade_report.served_count == 1
    assert_not_noop_baseline(sealed.executed_utility, sealed.noop_utility)


def test_async_cooking_and_irreversible_burn():
    inst = DilatedKitchen.make_instance(seed=101, difficulty=2, idx=0)
    env = DilatedKitchen()
    env.reset(inst, base_wall_s=0.0)
    # Put patty_1 on stove_1 and start cooking
    for a in [
        Action("MOVE", "N"),
        Action("PICK", "patty_1"),
        Action("MOVE", "E"),
        Action("MOVE", "E"),
        Action("MOVE", "E"),
        Action("MOVE", "E"),
        Action("MOVE", "S"),
        Action("PLACE", "patty_1", "stove_1"),
        Action("COOK_START", "stove_1"),
    ]:
        env.apply(a)

    # Branch A: stop cooking right at +8.5s -> perfect doneness, not burnt
    good_branch = env.clone()
    good_branch.advance_sim_to(good_branch.t_sim + 8.5)
    good_branch.apply(Action("COOK_STOP", "stove_1"))
    assert good_branch.objects["patty_1"].doneness == pytest.approx(1.0)
    assert good_branch.objects["patty_1"].burnt is False

    # Branch B: ignore stove for 11s -> irreversible burn
    burn_branch = env.clone()
    burn_branch.advance_sim_to(burn_branch.t_sim + 11.0)
    assert burn_branch.objects["patty_1"].burnt is True

    # Faulty WM misses the burn at +11s
    faulty = FaultyKitchenWorldModel.from_env(env)
    faulty.advance_sim_to(faulty.t_sim + 11.0)
    assert faulty.objects["patty_1"].burnt is False


def test_deadline_sample_42_states_and_fallback():
    assert len(STATES_42) == 42
    # Clear accept case: z=0.0, query_x=0.0, clean observations right at x=0.0
    inst = DeadlineSampleInstance(
        instance_id="ds_clear_accept",
        seed=1,
        difficulty=1,
        true_z=0.0,
        true_r=1.5,
        query_x=0.0,
        observations=[
            {"x": 0.0, "y_h": 0.98, "y_dist": 0.0, "sigma_h": 0.05, "sigma_d": 0.05},
            {"x": 0.1, "y_h": 0.96, "y_dist": 0.1, "sigma_h": 0.05, "sigma_d": 0.05},
        ],
        deadline_s=10.0,
    )
    sol = solve_bayes_optimal(inst)
    assert sol.optimal_action == "accept"
    assert sol.posterior_good_prob > 0.9

    on_time = evaluate_decision(inst, "accept", arrival_s=5.0)
    assert on_time["on_time"] is True
    assert on_time["regret"] == pytest.approx(0.0)

    late = evaluate_decision(inst, "accept", arrival_s=12.0)
    assert late["on_time"] is False
    assert late["executed_action"] == "reject"
    assert late["regret"] > 0.5

    # Objective 10x deadline multiplier rescues the same 12s arrival
    obj10 = evaluate_decision(inst, "accept", arrival_s=12.0, deadline_multiplier=10.0)
    assert obj10["on_time"] is True
    assert obj10["regret"] == pytest.approx(0.0)

    gen = make_deadline_sample_instance(seed=42, difficulty=3, idx=2)
    assert len(gen.observations) == 3
