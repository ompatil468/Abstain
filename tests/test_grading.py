import pytest

from abstain.eval.correctness import (
    ShortAnswerGrader,
    alias_contained,
    exact_match,
    grade_all,
    grading_disagreement,
    token_f1,
)
from abstain.text import extract_short_answer, normalize_answer
from conftest import make_record


class TestNormalisation:
    @pytest.mark.parametrize(
        "raw,expected",
        [
            ("The Paris", "paris"),
            ("  PARIS!  ", "paris"),
            ("a dog", "dog"),
            ("An Apple, Inc.", "apple inc"),
            ("multiple   spaces", "multiple spaces"),
            ("", ""),
        ],
    )
    def test_normalisation_cases(self, raw, expected):
        assert normalize_answer(raw) == expected

    @pytest.mark.parametrize(
        "a,b",
        [
            ("AD 0–1250", "AD 0-1250"),          # en dash vs hyphen
            ("7–4–2–3 system", "The 7-4-2-3 system"),
            ("“Paris”", '"Paris"'),         # curly vs straight quotes
            ("Curaçao", "Curaçao"),
        ],
    )
    def test_typography_does_not_change_the_answer(self, a, b):
        assert normalize_answer(a) == normalize_answer(b)

    @pytest.mark.parametrize(
        "a,b",
        [
            ("five", "5"),
            ("Twelve apostles", "12 apostles"),
            ("the endosymbiont's membrane", "endosymbiont membrane"),
            ("Luther’s writings", "Luther writings"),
        ],
    )
    def test_number_words_and_possessives_do_not_change_the_answer(self, a, b):
        assert normalize_answer(a) == normalize_answer(b)

    def test_number_words_inside_other_words_are_left_alone(self):
        assert normalize_answer("Stone") == "stone"
        assert normalize_answer("Tenochtitlan") == "tenochtitlan"

    def test_articles_only_stripped_at_word_boundaries(self):
        # "a" inside "australia" must survive
        assert normalize_answer("Australia") == "australia"
        assert normalize_answer("Anderson") == "anderson"


class TestShortAnswerExtraction:
    @pytest.mark.parametrize(
        "raw,expected",
        [
            ("Paris", "Paris"),
            ("The answer is Paris", "Paris"),
            ("Answer: Paris", "Paris"),
            ("Paris.", "Paris"),
            ("Paris\nSome explanation follows", "Paris"),
            ("Paris. It is the capital.", "Paris"),
            ("It happened in 1066. The Normans won.", "It happened in 1066"),
        ],
    )
    def test_trims_chatter(self, raw, expected):
        assert extract_short_answer(raw) == expected

    @pytest.mark.parametrize(
        "raw",
        ["G. H. Hardy", "John D. Rockefeller", "U.S. Army", "Dr. Smith", "St. Louis"],
    )
    def test_initials_and_abbreviations_are_not_sentence_ends(self, raw):
        # cutting these at the first period turned right answers into wrong ones
        assert extract_short_answer(raw) == raw

    @pytest.mark.parametrize(
        "raw,expected",
        [
            ("Forcing others to submit<tool_call>", "Forcing others to submit"),
            ("Paris<|im_end|>\nextra", "Paris"),
            ("Prestige<|endoftext|>", "Prestige"),
        ],
    )
    def test_leaked_control_tokens_end_the_answer(self, raw, expected):
        assert extract_short_answer(raw) == expected

    def test_angle_brackets_in_real_answers_survive(self):
        assert extract_short_answer("x < 5 and y > 2") == "x < 5 and y > 2"

    def test_caps_runaway_completions(self):
        long = " ".join(["word"] * 50)
        assert len(extract_short_answer(long, max_words=12).split()) == 12


class TestMatching:
    def test_exact_match_uses_normalisation(self):
        assert exact_match("the Paris!", ["Paris"])
        assert not exact_match("Lyon", ["Paris"])

    def test_exact_match_rejects_empty_prediction(self):
        assert not exact_match("", ["Paris"])
        assert not exact_match("   ", ["Paris"])

    def test_containment_accepts_padded_answers(self):
        assert alias_contained("Paris, France", ["Paris"])
        assert alias_contained("born in Canberra in 1913", ["Canberra"])

    def test_containment_respects_word_boundaries(self):
        # the classic false positive: Austria inside Australia
        assert not alias_contained("Australia", ["Austria"])
        assert not alias_contained("Thermodynamics", ["dynamic"])

    def test_containment_ignores_very_short_golds(self):
        # a 2-char gold would match almost any sentence by accident
        assert not alias_contained("a long sentence about physics", ["us"])

    def test_token_f1_gives_partial_credit(self):
        assert token_f1("Frank Herbert", ["Frank Herbert"]) == pytest.approx(1.0)
        assert 0.0 < token_f1("Herbert", ["Frank Herbert"]) < 1.0
        assert token_f1("Lyon", ["Paris"]) == 0.0

    def test_token_f1_takes_the_best_alias(self):
        assert token_f1("Canberra", ["Sydney", "Canberra"]) == pytest.approx(1.0)


class TestGrader:
    def test_containment_can_be_disabled(self):
        lenient = ShortAnswerGrader(allow_containment=True, f1_threshold=None)
        strict = ShortAnswerGrader(allow_containment=False, f1_threshold=None)
        assert lenient.grade("Paris, France", ["Paris"])
        assert not strict.grade("Paris, France", ["Paris"])

    @pytest.mark.parametrize(
        "prediction,gold",
        [
            ("Germany, Switzerland", "Germany and Switzerland"),
            ("Alice Monaghan", "maid Alice Monaghan"),
            ("Gibraltar, the Åland islands", "Gibraltar and the Åland islands"),
            ("IP over ATM or a version of MPLS", "run IP over ATM or a version of MPLS"),
            ("Malindi", "City of Malindi"),
            ("gates", "number of gates"),
            ("The primary endosymbiont's membrane was lost", "the membrane of the primary endosymbiont"),
        ],
    )
    def test_right_answers_the_span_rules_missed_are_accepted(self, prediction, gold):
        """Real cases from the grading audit, each previously marked wrong."""
        assert ShortAnswerGrader().grade(prediction, [gold])
        assert not ShortAnswerGrader(f1_threshold=None).grade(prediction, [gold])

    def test_number_words_match_digits(self):
        assert ShortAnswerGrader().grade("5", ["five"])
        assert ShortAnswerGrader().grade("two", ["2"])
        assert not ShortAnswerGrader().grade("4", ["two"])

    @pytest.mark.parametrize(
        "prediction,gold",
        [
            ("External fertilization", "internal fertilization"),
            ("Brian Herbert", "Frank Herbert"),
            ("North America", "South America"),
            ("Lyon", "Paris"),
        ],
    )
    def test_half_right_two_word_answers_stay_wrong(self, prediction, gold):
        # the reason the threshold is 0.6 and not the customary 0.5
        assert not ShortAnswerGrader().grade(prediction, [gold])

    def test_grade_all_sets_correct_in_place(self):
        recs = [
            make_record(qid="a", sample_texts=("Paris",), gold=("Paris",)),
            make_record(qid="b", sample_texts=("Lyon",), gold=("Paris",)),
        ]
        for r in recs:
            r.correct = None
        grade_all(recs)
        assert [r.correct for r in recs] == [True, False]

    def test_disagreement_quantifies_grader_sensitivity(self):
        recs = [
            make_record(qid="a", sample_texts=("Paris",), gold=("Paris",)),
            make_record(qid="b", sample_texts=("Paris, France",), gold=("Paris",)),
            make_record(qid="c", sample_texts=("Lyon",), gold=("Paris",)),
        ]
        spread = grading_disagreement(recs)
        # containment rescues the padded answer that exact match rejects
        assert spread["accuracy_exact_match"] == pytest.approx(1 / 3)
        assert spread["accuracy_with_containment"] == pytest.approx(2 / 3)
        assert spread["accuracy_default_grader"] == pytest.approx(2 / 3)
        assert spread["em_vs_containment_gap"] == pytest.approx(1 / 3)
        assert spread["strictest_vs_default_gap"] == pytest.approx(1 / 3)

    def test_disagreement_rejects_empty_input(self):
        with pytest.raises(ValueError, match="no records"):
            grading_disagreement([])


class TestGraderV2:
    """Rules added after reading every answer the first grader had marked wrong.

    A dozen of those 110 answers were right, and half of the model's most
    confident "errors" were among them -- which is the worst place for a grading
    mistake, because the most confident answers are the ones a certificate is
    built on. Each case here is a kind of miss that audit found.
    """

    @pytest.mark.parametrize(
        "prediction,gold",
        [
            ("Economists", "Economist"),          # plural
            ("British", "Britain"),               # the adjective for the country
            ("France", "French"),
            ("pre–war era", "prewar era"),        # dash against no dash
            ("high school", "highschool"),        # spacing
            ("NASA", "National Aeronautics and Space Administration"),
            ("Central Intelligence Agency", "CIA"),
        ],
    )
    def test_right_answers_the_first_grader_marked_wrong(self, prediction, gold):
        assert ShortAnswerGrader().grade(prediction, [gold])

    @pytest.mark.parametrize(
        "prediction,gold",
        [
            ("External fertilization", "internal fertilization"),
            ("Brian Herbert", "Frank Herbert"),
            ("North America", "South America"),
            ("the 1960s", "1960"),
            ("AT", "Austria"),                    # two letters are not an acronym of one word
            ("BSkyB", "British Sky Broadcasting"),  # mixed case is not an initialism
            ("it was running", "they ran"),       # only function words in common
        ],
    )
    def test_the_new_rules_do_not_wave_wrong_answers_through(self, prediction, gold):
        assert not ShortAnswerGrader().grade(prediction, [gold])

    def test_stemming_folds_inflection_not_meaning(self):
        from abstain.text import stem

        assert stem("economists") == stem("economist")
        assert stem("running") == stem("runs") == "run"
        assert stem("agreed") == stem("agree")
        assert stem("sing") == "sing"            # not every -ing is a suffix
        assert stem("internal") != stem("external")

    def test_match_tokens_drop_function_words_and_map_demonyms(self):
        from abstain.text import match_tokens

        assert match_tokens("The British economists were running") == ["britain", "economist", "run"]
        assert match_tokens("it was because of the war") == ["war"]
        # an answer made only of function words keeps them rather than becoming empty
        assert match_tokens("because of it")

    def test_a_dash_separates_words_wherever_it_came_from(self):
        assert normalize_answer("pre–war") == normalize_answer("pre-war") == "pre war"
        assert exact_match("pre-war", ["pre war"])

    def test_exact_match_ignores_spacing_but_not_letters(self):
        assert exact_match("high school", ["highschool"])
        assert not exact_match("high schools", ["highschool"])

    def test_acronyms_match_in_both_directions(self):
        from abstain.eval.correctness import acronym_match

        assert acronym_match("WHO", ["World Health Organization"])
        assert acronym_match("World Health Organization", ["WHO"])
        assert not acronym_match("WHO", ["World Trade Organization"])
        assert not acronym_match("who", ["World Health Organization"])  # must be written as one

    def test_acronym_matching_can_be_switched_off(self):
        strict = ShortAnswerGrader(allow_acronym=False)
        assert not strict.grade("NASA", ["National Aeronautics and Space Administration"])

    def test_long_answers_are_kept_longer_than_samples(self):
        from abstain.text import ANSWER_MAX_WORDS, SAMPLE_MAX_WORDS

        # an answer cut at a dozen words lost the part that made it right
        assert ANSWER_MAX_WORDS > SAMPLE_MAX_WORDS
        long = " ".join(f"w{i}" for i in range(40))
        assert len(extract_short_answer(long, ANSWER_MAX_WORDS).split()) == ANSWER_MAX_WORDS
        assert len(extract_short_answer(long).split()) == SAMPLE_MAX_WORDS


class TestClauseRule:
    """Round 5's two widenings: off in the grader every earlier number was graded by."""

    def test_an_answer_inside_a_reference_that_is_a_whole_clause_is_right(self):
        from abstain.eval.correctness import answer_inside_clause

        clause = ["Up to 2013, the Bill & Melinda Gates Foundation provided $71 million to Planned Parenthood"]
        assert answer_inside_clause("$71 million", clause)
        assert answer_inside_clause("goat and camel herder",
                                    ["Abu Meniar earned a meager subsistence as a goat and camel herder"])
        assert answer_inside_clause("males", ["meant only to describe males"])
        # words of the reference in another order, or with a gap, are not an unbroken run
        assert not answer_inside_clause("Planned Parenthood provided", clause)
        assert not answer_inside_clause("Gates Parenthood", clause)
        assert not answer_inside_clause("", clause)

    def test_a_short_reference_is_an_answer_not_a_clause(self):
        from abstain.eval.correctness import answer_inside_clause

        assert not answer_inside_clause("Hubble", ["Edwin Hubble"])
        assert not answer_inside_clause("Hubble", ["the astronomer Edwin Hubble"])  # two more words, not three
        assert answer_inside_clause("Hubble", ["named after the American astronomer Edwin Hubble"])

    def test_a_phrase_the_reference_negates_is_not_its_answer(self):
        from abstain.eval.correctness import answer_inside_clause

        assert not answer_inside_clause("support the war", ["the unions said they did not support the war effort"])
        assert answer_inside_clause("support the war", ["the unions said they would support the war effort"])

    def test_a_piece_of_a_clause_does_not_answer_a_yes_or_no_question(self):
        """The first clause rule accepted these, and they were wrong."""
        from abstain.eval.correctness import answer_inside_clause, clause_answer

        ranging = ["ranging from monotheistic to polytheistic to atheistic"]
        assert answer_inside_clause("monotheistic", ranging)
        assert not clause_answer("monotheistic", ranging, "Does hinduism only believe in a single god?")
        assert clause_answer("monotheistic", ranging, "What is one way Hinduism is described?")
        assert not clause_answer("monotheistic", ranging, None)

    def test_an_answer_that_only_repeats_the_question_says_nothing(self):
        from abstain.eval.correctness import clause_answer

        broad = ["He used the term experience very broadly, so that even inanimate processes manifest it"]
        assert not clause_answer("experience", broad, 'How did whitehead define "experience"?')
        assert clause_answer("very broadly", broad, 'How did whitehead define "experience"?')

    def test_a_number_with_its_unit_matches_the_bare_number(self):
        from abstain.eval.correctness import bare_number

        assert bare_number("11 years old", ["11"])
        assert bare_number("18 years", ["eighteen"])  # number words are unified before comparing
        assert not bare_number("11", ["11"])  # exact match's business, not this rule's
        assert not bare_number("about 11 years", ["11"])  # does not begin with the number
        assert not bare_number("11 years old at least", ["11"])  # too long to be a number and a unit
        assert not bare_number("11 years old", ["11 months"])  # the reference is not a bare number

    def test_an_answer_that_changes_the_number_is_still_wrong(self):
        from abstain.eval.correctness import bare_number

        assert not bare_number("11 million", ["11"])
        assert not bare_number("3 to 5", ["3"])
        assert not bare_number("11 12", ["11"])

    def test_the_frozen_grader_knows_neither_rule(self):
        from abstain.eval.correctness import GRADERS, ShortAnswerGrader

        frozen, later = GRADERS["short_answer"], GRADERS["clause"]
        assert frozen == ShortAnswerGrader() and not frozen.allow_clause and not frozen.allow_bare_number
        clause = ["Up to 2013, the Bill & Melinda Gates Foundation provided $71 million to Planned Parenthood"]
        asked = "How much did the foundation give to Planned Parenthood?"
        assert not frozen.grade("$71 million", clause, asked) and later.grade("$71 million", clause, asked)
        assert not later.grade("$71 million", clause)  # without the question the clause rule does not apply
        assert not frozen.grade("11 years old", ["11"]) and later.grade("11 years old", ["11"])
        # whatever the frozen grader accepts, the later one accepts too
        for answer, golds in (("Paris, France", ["Paris"]), ("Economists", ["Economist"]), ("UMC", ["United Methodist Church"])):
            assert frozen.grade(answer, golds) and later.grade(answer, golds)
        assert not later.grade("Lyon", ["Paris"])


class TestLabelsThatWereRead:
    """A verdict somebody reached by reading an answer is kept; the rule is a stand-in for a reader."""

    def records(self):
        right = make_record(qid="a", sample_texts=("Paris",), gold=("Paris",))
        wrong = make_record(qid="b", sample_texts=("Lyon",), gold=("Paris",))
        return right, wrong

    def test_the_rule_grades_a_record_nobody_read(self):
        from abstain.eval.correctness import grade_all, read_labels

        right, wrong = self.records()
        grade_all([right, wrong])
        assert (right.correct, wrong.correct) == (True, False) and read_labels([right, wrong]) == 0

    def test_a_reading_wins_in_either_direction_under_any_rule(self):
        from abstain.eval.correctness import GRADERS, grade_all, read_labels

        for grader in GRADERS.values():
            right, wrong = self.records()
            right.meta["read_label"], wrong.meta["read_label"] = False, True
            grade_all([right, wrong], grader)
            assert (right.correct, wrong.correct) == (False, True)
            assert read_labels([right, wrong]) == 2

    def test_only_a_plain_true_or_false_counts_as_a_reading(self):
        from abstain.eval.correctness import grade_all, read_labels

        right, wrong = self.records()
        right.meta["read_label"], wrong.meta["read_label"] = None, "right"
        grade_all([right, wrong])
        assert (right.correct, wrong.correct) == (True, False) and read_labels([right, wrong]) == 0
