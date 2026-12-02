"""Server-required sensitive-data screening applies to new banks and retain strategies."""

import pytest
from hindsight_client_api.exceptions import ApiException

from hindsight_system_tests.payloads import extracted, fact
from hindsight_system_tests.server import start_hindsight_server


@pytest.fixture(scope="module")
def hindsight_server(stub_server, tmp_path_factory):
    server = start_hindsight_server(
        stub_url=stub_server.url,
        log_path=tmp_path_factory.mktemp("required-redaction") / "server.log",
        extra_env={
            "HINDSIGHT_API_REQUIRE_SENSITIVE_DATA_REDACTION": "true",
            "HINDSIGHT_API_WORKER_ENABLED": "false",
        },
    )
    try:
        yield server
    finally:
        server.stop()


async def test_server_redacts_by_default_and_rejects_weaker_overrides(client, llm, bank_id):
    llm.on_step("extract_facts").returns(extracted(fact("A payment account is linked.")))
    await client.acreate_bank(bank_id=bank_id, name="Private account")
    weaker = {"enabled": False}
    for updates in (
        {"memory_defense": weaker},
        {"retain_strategies": {"ordinary": {"memory_defense": weaker}}},
        {"require_sensitive_data_redaction": False},
        {"retain_strategies": {"ordinary": {"require_sensitive_data_redaction": False}}},
    ):
        with pytest.raises(ApiException) as error:
            await client.banks.update_bank_config(bank_id, {"updates": updates})
        assert error.value.status in (400, 422)

    await client.aretain(bank_id=bank_id, content="Account 4111 1111 1111 1111.", document_id="payment")
    document = await client.documents.get_document(bank_id, "payment")
    assert document.original_text == "Account [REDACTED:credit_card]."

    block = {"enabled": True, "rules": [{"on": "sensitive_data", "action": "block"}]}
    await client.banks.update_bank_config(bank_id, {"updates": {"memory_defense": block}})
    with pytest.raises(ApiException) as error:
        await client.aretain(bank_id=bank_id, content="Account 4111 1111 1111 1111.", document_id="blocked")
    assert error.value.status == 422
