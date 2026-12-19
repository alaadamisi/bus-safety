from bus_safety.adapters.console_sink import ConsoleSink
from bus_safety.application.ports import AlertSink
from bus_safety.domain.models import Alert, AlertLevel, AlertSource


def make(ts=12.345):
    return Alert(AlertSource.WINDOW, AlertLevel.CRITICAL, "w1", "Passenger outside window w1", ts)


def test_follows_the_port():
    assert isinstance(ConsoleSink(), AlertSink)


def test_prints_time_source_level_and_message(capsys):
    ConsoleSink().emit(make())
    out = capsys.readouterr().out
    assert "12.35s" in out
    assert "WINDOW" in out
    assert "CRITICAL" in out
    assert "Passenger outside window w1" in out


def test_one_line_per_alert(capsys):
    sink = ConsoleSink()
    sink.emit(make(1.0))
    sink.emit(make(2.0))
    assert len(capsys.readouterr().out.strip().splitlines()) == 2
