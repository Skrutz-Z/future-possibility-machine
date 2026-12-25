from possibility_machine.followup import FollowUpBot
from possibility_machine.llm import Provider


def test_probability_question(demo_run):
    a = FollowUpBot(demo_run, "S1").ask("How likely is this?")
    assert "S1.probability" in a.citations and "likely" in a.text


def test_figures_question_cites_calculation(demo_run):
    a = FollowUpBot(demo_run, "S1").ask("How much revenue could we lose?")
    assert "K1.revenue" in a.citations


def test_unrelated_question_is_refused(demo_run):
    a = FollowUpBot(demo_run, "S2").ask("Who won the world cup?")
    assert a.mode == "no-answer" and "don't have data" in a.text


def test_bot_only_sees_its_scenario(demo_run):
    bot = FollowUpBot(demo_run, "S2")
    assert not any(i.startswith(("S1.", "S3.", "K1.", "K3.")) for i, _ in bot.docs)


class FakeModel(Provider):
    name = "fake"

    def __init__(self, reply):
        super().__init__("m")
        self.reply = reply

    def complete(self, system, user, json_mode=False):
        assert "Use ONLY the context passages" in system
        return self.reply


def test_model_answer_is_number_checked(demo_run):
    k1 = next(e for e in demo_run.evidence if e.id == "K1.revenue")
    change = k1.text.rsplit("a change of ", 1)[1].rstrip(".")
    good = FollowUpBot(
        demo_run,
        "S1",
        provider=FakeModel(f"Unlikely. Revenue would change by {change} [K1.revenue]."),
    ).ask("How much could we lose?")
    assert good.mode == "model" and good.citations == ["K1.revenue"]
    bad = FollowUpBot(demo_run, "S1", provider=FakeModel("You would lose 2.7 million.")).ask(
        "How much could we lose?"
    )
    assert bad.mode == "model-fallback" and "could not verify" in bad.text
