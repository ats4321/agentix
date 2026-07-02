import numpy as np

from agentix.memory import LongTermMemory, ShortTermMemory, cosine_similarity


def test_short_term_window():
    stm = ShortTermMemory(window=3)
    for i in range(5):
        stm.add("user", str(i))
    msgs = stm.get()
    assert len(msgs) == 3
    assert [m["content"] for m in msgs] == ["2", "3", "4"]


def test_cosine_similarity():
    a = np.array([1.0, 0.0])
    assert cosine_similarity(a, a) == 1.0
    assert cosine_similarity(a, np.array([0.0, 1.0])) == 0.0
    assert cosine_similarity(a, np.zeros(2)) == 0.0


def test_store_and_retrieve_ranking(tmp_path):
    ltm = LongTermMemory(tmp_path / "m.db")
    ltm.store("cats are animals", np.array([1.0, 0.0, 0.0], dtype=np.float32))
    ltm.store("dogs are animals", np.array([0.9, 0.1, 0.0], dtype=np.float32))
    ltm.store("the sky is blue", np.array([0.0, 0.0, 1.0], dtype=np.float32))

    top = ltm.retrieve(np.array([1.0, 0.0, 0.0], dtype=np.float32), top_k=2)
    assert top[0] == "cats are animals"
    assert "the sky is blue" not in top
    assert len(top) == 2


def test_clear(tmp_path):
    ltm = LongTermMemory(tmp_path / "m.db")
    ltm.store("fact", np.array([1.0], dtype=np.float32))
    assert len(ltm.list_all()) == 1
    ltm.clear()
    assert ltm.list_all() == []
