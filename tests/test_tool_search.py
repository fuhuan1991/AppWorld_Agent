import pytest

from appworld_agent.toolBox.tool_search import TextNormalizer, ToolSearchIndex


@pytest.fixture
def normalizer():
    return TextNormalizer()


def test_normalization_preserves_negative_actions_and_unifies_word_forms(normalizer):
    tokens = normalizer.normalize
    assert tokens("MARK_thread.Archived threads-42") == tokens("mark thread archiving archive 42")
    assert tokens("sent paid") == tokens("send pay")
    assert tokens("unarchive") == tokens("unarchived unarchiving")
    assert tokens("not spam") != tokens("spam")
    for word in ["archive", "read", "star", "like", "subscribe"]:
        assert tokens(word).isdisjoint(tokens("un" + word))


@pytest.fixture
def bank_docs():
    return {"bank": {
        "transfer": {"description": "Pay.", "parameters": [{"name": "pay", "description": "Pay."}]},
        "send_cash": {"description": "Send."},
        "bill": {"description": "Send.", "parameters": [{"name": "pay"}]},
        "send_card": {"description": "Send."},
    }}


def test_rarer_terms_outweigh_equal_base_scores(bank_docs, normalizer):
    index = ToolSearchIndex(bank_docs, normalizer)
    # Two tools mention pay and three mention send. Each tool counts once per term.
    assert index._global_idf["pay"] == pytest.approx(1.510826)
    assert index._global_idf["send"] == pytest.approx(1.223144)
    expected = ["bank.bill", "bank.send_card", "bank.send_cash"]
    for keywords in (["pay", "send", "paid", "pay"], ["send", "pay"], ["pay", "unknown", "send"]):
        assert index.search([{"keywords": keywords}]) == (expected, [])


@pytest.mark.parametrize("extra_descriptions", [[], ["Pay send.", "", ""]])
def test_equal_idf_preserves_name_hits_and_alphabetical_ties(bank_docs, normalizer, extra_descriptions):
    bank_docs["bank"]["credit"] = {"description": "Pay."}
    # With eight tools, 5 * idf and 3 * idf + 2 * idf differ by one floating-point step.
    for i, description in enumerate(extra_descriptions):
        bank_docs["bank"][f"extra_{i}"] = {"description": description}
    index = ToolSearchIndex(bank_docs, normalizer)
    names, misses = index.search([{"keywords": ["pay", "send"]}])
    assert names == ["bank.send_card", "bank.send_cash", "bank.bill"]
    assert misses == []


def test_common_token_parameters_do_not_hide_login(normalizer):
    # Match the observed Gmail frequencies without requiring installed AppWorld data.
    tools = {"login": {"description": "Login to your account.", "parameters": [{"name": "password"}]}}
    for i in range(41):
        parameters = []
        if i < 36:
            parameters.append({"name": "access_token", "description": "From login."})
        if i < 6:
            parameters.append({"name": "file_system_access_token", "description": "From file system login."})
        tools[f"action_{i}"] = {"description": "Account action.", "parameters": parameters}

    index = ToolSearchIndex({"gmail": tools}, normalizer)
    idf = index._idf_by_app["gmail"]
    assert idf["account"] == 1.0
    assert idf["password"] == 2.0
    assert idf["login"] == 2.0
    assert idf["access"] == idf["token"] == pytest.approx(1.150282)
    names, misses = index.search([{"app_name": "gmail", "keywords": ["login", "access token"]}])
    assert names[0] == "gmail.login"
    assert misses == []


def test_local_and_global_queries_use_different_document_frequencies(normalizer):
    docs = {
        "a": {name: {"description": ""} for name in ("alpha", "beta", "alpha_extra")},
        "b": {name: {"description": ""} for name in ("beta_extra", "beta_more")},
    }
    index = ToolSearchIndex(docs, normalizer)
    local = {"app_name": "a", "keywords": ["alpha", "beta"]}
    across_apps = {"keywords": ["alpha", "beta"]}
    assert index.search([local])[0] == ["a.beta", "a.alpha", "a.alpha_extra"]
    assert index.search([across_apps])[0] == ["a.alpha", "a.alpha_extra", "a.beta"]
    assert index.search([local, across_apps]) == (["a.beta", "a.alpha", "a.alpha_extra"], [])


def test_empty_and_single_tool_scopes(normalizer):
    query = {"keywords": ["lookup"]}
    miss = ([], [{"query_index": 0, "reason": "no_match"}])
    assert ToolSearchIndex({}, normalizer).search([query]) == miss

    index = ToolSearchIndex({"empty": {}, "mail": {"lookup": {"description": ""}}}, normalizer)
    assert index.search([dict(query, app_name="empty")]) == miss
    assert index._global_idf == index._idf_by_app["mail"] == {"lookup": 1.0}
    assert index.search([query]) == (["mail.lookup"], [])


def test_parameter_prose_is_searchable_except_for_access_token_boilerplate(normalizer):
    docs = {"mail": {
        "login": {"description": "Sign in."},
        "list_threads": {"description": "Show threads.", "parameters": [
            {"name": "access_token", "description": "Token obtained from mail login."},
            {"name": "from_email", "description": "Filter messages by sender."},
        ]},
    }}
    index = ToolSearchIndex(docs, normalizer)
    assert index.search([{"keywords": ["login"]}])[0] == ["mail.login"]
    assert index.search([{"keywords": ["sender"]}])[0] == ["mail.list_threads"]
    assert index.search([{"keywords": ["access_token"]}])[0] == ["mail.list_threads"]


def test_gmail_query_groups_keep_both_filtering_and_archiving_tools(normalizer):
    filters = [{"name": name} for name in ("label", "read", "starred", "archived")]
    gmail = {
        f"show_{folder}_threads": {"description": "Show threads.", "parameters": filters}
        for folder in ["archived", "inbox", "outbox", "spam"]
    }
    gmail["mark_thread_archived"] = {"description": "Mark a thread as archived."}
    gmail["mark_thread_unarchived"] = {"description": "Mark a thread as unarchived."}
    index = ToolSearchIndex({"gmail": gmail}, normalizer)
    names, misses = index.search([
        {"app_name": "gmail", "keywords": ["show inbox outbox threads", "read", "starred", "label"]},
        {"app_name": "gmail", "keywords": ["mark", "thread", "archive"]},
    ])
    assert names[:3] == ["gmail.show_inbox_threads", "gmail.mark_thread_archived", "gmail.show_outbox_threads"]
    assert misses == []
    assert index.search([{"keywords": ["unarchive"]}])[0] == ["gmail.mark_thread_unarchived"]


def test_exact_names_scope_and_misses_do_not_fall_back_to_other_apps(normalizer):
    docs = {
        "mail": {"show": {"description": "Show."}, "show_all": {"description": "Show all."}},
        "music": {"show": {"description": "Show."}},
    }
    index = ToolSearchIndex(docs, normalizer)
    assert index.search([{"keywords": ["show"]}])[0] == ["mail.show", "music.show", "mail.show_all"]
    assert index.search([{"app_name": " MAIL ", "keywords": ["Show"]}])[0] == ["mail.show"]
    names, misses = index.search([
        {"keywords": [" MUSIC.SHOW "]},
        {"app_name": "calendar", "keywords": ["show"]},
        {"app_name": "mail", "keywords": ["music.show"]},
        {"keywords": [" -/! "]},
        {"keywords": ["mail.show_missing"]},
        {"keywords": ["unknown"]},
    ])
    assert names == ["music.show"]
    assert misses == [
        {"query_index": 1, "reason": "unknown_app"},
        {"query_index": 2, "reason": "app_mismatch"},
        {"query_index": 3, "reason": "no_terms"},
        {"query_index": 4, "reason": "no_match"},
        {"query_index": 5, "reason": "no_match"},
    ]
    assert index.search([{"keywords": ["unknown"]}]) == ([], [{"query_index": 0, "reason": "no_match"}])


def test_name_words_in_order_break_ties_without_losing_other_matches(normalizer):
    docs = {"mail": {
        "show_thread": {"description": "Show a thread."},
        "show_threads": {"description": "Show threads."},
        "show_archived_threads": {"description": "Show archived threads."},
        "show_inbox_threads": {"description": "Show inbox threads."},
        "show_outbox_threads": {"description": "Show outbox threads."},
        "move_inbox_to_archive": {"description": "Archive."},
        "move_archive_to_inbox": {"description": "Restore."},
    }}
    index = ToolSearchIndex(docs, normalizer)
    names, _ = index.search([{"keywords": ["show", "thread"]}])
    assert names[0] == "mail.show_thread" and len(names) == 3
    assert index.search([{"keywords": ["show threads"]}])[0][0] == "mail.show_threads"
    assert index.search([{"keywords": ["move inbox to archive"]}])[0][0] == "mail.move_inbox_to_archive"


def test_unrequested_negation_loses_a_tie(normalizer):
    docs = {"mail": {
        "mark_thread_not_spam": {"description": "Mark a thread as not spam."},
        "mark_thread_spam": {"description": "Mark a thread as spam."},
    }}
    index = ToolSearchIndex(docs, normalizer)
    assert index.search([{"keywords": ["mark", "spam"]}])[0][0] == "mail.mark_thread_spam"
    assert index.search([{"keywords": ["mark", "not", "spam"]}])[0][0] == "mail.mark_thread_not_spam"


def test_merge_deduplicates_full_names_and_preserves_first_choices_under_limit(normalizer):
    docs = {app: {f"find_{suffix}": {"description": ""} for suffix in "abc"} for app in "abcdefgh"}
    index = ToolSearchIndex(docs, normalizer)
    queries = [{"app_name": app, "keywords": ["find"]} for app in docs]
    names, _ = index.search(queries)
    assert names == [f"{app}.find_a" for app in docs]
    names, _ = index.search([queries[0], *queries[:3]])
    assert names == [
        "a.find_a", "b.find_a", "c.find_a", "a.find_b", "b.find_b", "c.find_b", "a.find_c", "b.find_c",
    ]
