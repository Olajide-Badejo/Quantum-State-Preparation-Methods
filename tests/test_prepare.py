import numpy as np
import pytest
from qiskit import qasm3, qpy
from qiskit.quantum_info import Statevector
from qiskit_ibm_runtime.fake_provider import FakeManilaV2

from qstateprep import devices, hardware
from qstateprep.cli import main
from qstateprep.devices import best_chain, get_device, use_backend
from qstateprep.evaluate import compile_circuit, estimated_success, evaluate
from qstateprep.methods import METHODS
from qstateprep.metrics import state_fidelity
from qstateprep.prepare import _best_case, _cnots, load_state, prepare, save_circuit, search
from qstateprep.states import haar, make_target, smooth


@pytest.mark.parametrize("family", ["haar", "ising"])
def test_search_agrees_with_trying_everything(family):
    """Skipping hopeless circuits must not change the pick."""
    target, device = make_target(family, 4, 0), get_device("sherbrooke", 4)
    best = prepare(target, device)
    everything = [
        evaluate(m.build(target, level, **({"seed": 0} if m.trained else {})), target, device)
        for m in METHODS.values()
        for level in m.levels(4)
    ]
    assert best.plan.f_estimated == pytest.approx(max(r["f_estimated"] for r in everything))


def test_search_skips_circuits_that_cannot_win():
    target, device = make_target("ising", 5, 0), get_device("sherbrooke", 5, noise_scale=3.0)
    tried = [c.level for c in search(target, device, ["blocks"])]
    levels = METHODS["blocks"].levels(5)
    assert tried == list(levels[: len(tried)]) and len(tried) < len(levels)


@pytest.mark.parametrize("name", ["variational", "blocks"])
@pytest.mark.parametrize("n", [2, 3, 5])
def test_best_case_is_never_beaten(name, n):
    device = get_device("marrakesh", n)
    for level in METHODS[name].levels(n)[:6]:
        compiled = compile_circuit(METHODS[name].build(haar(n, 0), level, seed=0), device)
        limit = _best_case(device, _cnots(name, level, n))
        assert estimated_success(compiled, device) <= limit + 1e-12


def test_load_state_reads_arrays_and_text(tmp_path):
    values = np.array([1, 2j, -1 + 1j, 0.5])
    np.save(tmp_path / "a.npy", values)
    (tmp_path / "a.txt").write_text("1\n0+2j\n-1+1j\n0.5\n")
    expected = values / np.linalg.norm(values)
    for name in ("a.npy", "a.txt"):
        np.testing.assert_allclose(load_state(tmp_path / name), expected)
    weights = np.array([1.0, 3.0, 0.0, 4.0])
    np.save(tmp_path / "p.npy", weights)
    loaded = load_state(tmp_path / "p.npy", probabilities=True)
    np.testing.assert_allclose(np.abs(loaded) ** 2, weights / 8, atol=1e-15)


@pytest.mark.parametrize(
    "values,probabilities",
    [([1, 2, 3], False), ([0, 0], False), ([1, -1], True), ([1, 1j], True), ([1], False)],
)
def test_unusable_input_is_rejected(tmp_path, values, probabilities):
    np.save(tmp_path / "x.npy", np.array(values))
    with pytest.raises(ValueError):
        load_state(tmp_path / "x.npy", probabilities)


def test_saved_circuits_prepare_the_state(tmp_path):
    target = smooth(4, 0)
    best = prepare(target, get_device("sherbrooke", 4), ["blocks"])
    path = save_circuit(best.circuit, tmp_path / "new" / "c.qpy")
    with path.open("rb") as file:
        loaded = qpy.load(file)[0]
    assert state_fidelity(target, Statevector(loaded).data) == pytest.approx(best.plan.f_ideal)
    path = save_circuit(best.circuit, tmp_path / "c.qasm", ["first", "second"])
    text = path.read_text()
    assert text.startswith("// first\n// second\nOPENQASM 3.0;")
    assert text.count("cx ") == best.level
    assert qasm3.dumps(best.circuit) in text
    with pytest.raises(ValueError, match="format"):
        save_circuit(best.circuit, tmp_path / "c.png")


@pytest.fixture
def live_manila(monkeypatch):
    """A fake backend in the role of a real device. The tables are restored afterwards."""
    for table in ("_live", "DEVICES", "MAX_QUBITS"):
        monkeypatch.setattr(devices, table, dict(getattr(devices, table)))
    yield FakeManilaV2()
    for cached in (devices._snapshot, best_chain, get_device):
        cached.cache_clear()


def test_a_live_backend_gives_the_same_device_as_its_snapshot(live_manila):
    name = use_backend(live_manila)
    assert name == "fake_manila"
    live, stored = get_device(name, 4), get_device("manila", 4)
    assert live.qubits == stored.qubits and live.two_qubit_gate == "cx"
    result, expected = (
        evaluate(METHODS["mps"].build(haar(4, 0), 2), haar(4, 0), d) for d in (live, stored)
    )
    assert result == expected


def test_new_calibration_replaces_the_old_one(live_manila):
    name = use_backend(live_manila)
    before = get_device(name, 2).qubits
    for pair in (before, before[::-1]):
        if pair in live_manila.target["cx"]:
            live_manila.target["cx"][pair].error = 0.5
    use_backend(live_manila)
    assert get_device(name, 2).qubits != before


def test_built_in_names_are_protected(live_manila):
    live_manila.name = "sherbrooke"
    with pytest.raises(ValueError, match="built-in"):
        use_backend(live_manila)


def test_prepare_command_writes_a_circuit(tmp_path, capsys):
    np.savetxt(tmp_path / "p.csv", [1, 4, 6, 4, 1, 1, 2, 1])
    out = tmp_path / "circuit.qasm"
    options = ["--probabilities", "--device", "manila", "--out", str(out)]
    main(["prepare", str(tmp_path / "p.csv"), *options])
    assert "predicted fidelity" in capsys.readouterr().out
    assert "qubit[3] q;" in out.read_text()
    main(["prepare", str(tmp_path / "p.csv"), *options, "--compiled"])
    assert "$0" in out.read_text()  # hardware qubits in OpenQASM 3


def test_measure_command_on_a_simulated_device(capsys):
    main(["measure", "--qubits", "2", "--device", "manila", "--paulis", "20", "--shots", "100"])
    text = capsys.readouterr().out
    assert "measured fidelity" in text and "of 100 shots" in text


def test_measure_command_on_a_real_device(live_manila, monkeypatch, capsys):
    """Everything but the connection itself, which is replaced by a local stand-in."""
    asked = []

    def connect(name=None, min_qubits=2):
        asked.append(name)
        return live_manila

    monkeypatch.setattr(hardware, "connect_backend", connect)
    options = ["--qubits", "3", "--paulis", "60", "--shots", "400"]
    main(["measure", "--ibm", "ibm_test", *options])
    text = capsys.readouterr().out
    assert asked == ["ibm_test"]
    predicted, measured = (
        float(text.split(f"{w} fidelity:")[1].split()[0]) for w in ("predicted", "measured")
    )
    assert measured == pytest.approx(predicted, abs=0.15)


@pytest.mark.parametrize(
    "arguments",
    [
        ["prepare", "missing.npy"],
        ["prepare", "--qubits", "11"],
        ["prepare", "--qubits", "3", "--out", "circuit.txt"],
        ["measure", "--qubits", "6", "--device", "manila"],
    ],
)
def test_commands_reject_bad_input(arguments):
    with pytest.raises(SystemExit):
        main(arguments)
