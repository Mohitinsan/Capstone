from streamlit.testing.v1 import AppTest


def test_dashboard():
    app = AppTest.from_file("main.py", default_timeout=30).run()
    assert not app.exception and len(app.metric) == 3
    for path in ["EDA", "supervised", "unsupervised task"]:
        app.switch_page(f"pages/{path}.py").run()
        assert not app.exception
        if path == "EDA":
            app.slider[0].set_range(67, 70).run()
            assert app.warning
        elif path == "supervised":
            print([m.value for m in app.metric])
            app.radio[0].set_value("Age regression").run()
            print([m.value for m in app.metric])
            assert len(app.metric) == 2
        else:
            print(app.metric[0].value)
            app.slider[0].set_value(3).run()
            assert len(app.dataframe[0].value) == 3
        assert not app.exception


if __name__ == "__main__":
    test_dashboard()
