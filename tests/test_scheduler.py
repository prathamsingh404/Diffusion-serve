from diffusionserve.models import Synthetic
from diffusionserve.scheduler import Scheduler, arrivals
from diffusionserve.state import Options, Request


def test_limits():
    s = Scheduler(Synthetic(), "fifo", capacity=2)
    rs = [Request(str(i)) for i in range(3)]
    for r in rs:
        s.add(r)
    assert rs[-1].status == "REJECTED"
    assert s.take() == rs[:1]
    rs[1].cancel.set()
    assert not s.take()


def test_ordering():
    s = Scheduler(Synthetic(), "aging")
    a = Request("a", Options(8), arrival=0)
    b = Request("b", Options(4), arrival=3, priority=10)
    c = Request("c", Options(8))
    for r in [a, b, c]:
        s.add(r)
    assert s.take() == [a, c]
    assert s.take() == [b]
    assert len(list(arrivals(10, 1, True))) == 10


def test_midstep():
    a = Synthetic()
    r = Request("a", Options(5, 5))
    other = Request("b", r.options)
    orig = a.forward

    def cancel(*args):
        r.cancel.set()
        return orig(*args)

    a.forward = cancel
    s = Scheduler(a)
    s.add(r)
    s.add(other)
    s.run(s.take())
    assert r.status == "CANCELLED" and other.status == "COMPLETED"
