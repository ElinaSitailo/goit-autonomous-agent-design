"""Тести persistence: стан у файлі SQLite, відновлення після «перезапуску», незалежність thread_id."""

from llm import OfflineScriptedLLM
from plan_execute import build_graph, initial_input, make_config, open_checkpointer, stream_until_executor_steps

LONG_TASK = (
    "Сплануй 4-денну поїздку до Парижа: погода на 4 дні, пам'ятки, "
    "правила безвізу для українців у ЄС і бюджет на 2 особи."
)
SHORT_TASK = "Яка погода у Львові на 2 дні та які пам'ятки є у Львові?"


def test_state_survives_process_restart(db_path):
    # Перший «процес»: зупиняємо посередині плану
    conn, saver = open_checkpointer(db_path)
    app = build_graph(llm=OfflineScriptedLLM(), checkpointer=saver)
    done = stream_until_executor_steps(app, make_config("restart"), initial_input(LONG_TASK), stop_after=2)
    assert done == 2
    conn.close()
    assert db_path.exists() and db_path.stat().st_size > 0

    # Другий «процес»: нове з'єднання, новий граф, той самий thread_id
    conn2, saver2 = open_checkpointer(db_path)
    try:
        app2 = build_graph(llm=OfflineScriptedLLM(), checkpointer=saver2)
        snapshot = app2.get_state(make_config("restart"))
        assert snapshot.values["current_step"] == 2
        assert len(snapshot.values["results"]) == 2
        assert snapshot.next == ("replanner",)

        out = app2.invoke(None, make_config("restart"), durability="sync")
        assert out["completed"] is True
        assert len(out["results"]) == len(out["plan"])
    finally:
        conn2.close()


def test_threads_have_independent_state(file_app):
    stream_until_executor_steps(file_app, make_config("A"), initial_input(LONG_TASK), stop_after=1)
    stream_until_executor_steps(file_app, make_config("B"), initial_input(SHORT_TASK), stop_after=1)
    b_step_before = file_app.get_state(make_config("B")).values["current_step"]

    # Завершення сесії A не змінює сесію B
    file_app.invoke(None, make_config("A"), durability="sync")
    assert file_app.get_state(make_config("B")).values["current_step"] == b_step_before

    # Новий thread_id починається з порожнього стану
    assert file_app.get_state(make_config("C")).values == {}
