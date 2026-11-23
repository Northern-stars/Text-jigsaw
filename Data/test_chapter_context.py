from __future__ import annotations

import json
from pathlib import Path

from Data.chapter_context import (
    DEFAULT_API_BASE_URL,
    OpenAIChapterSummaryClient,
    extract,
    make_openai_client,
    write_records,
)


def test_manga109_extracts_provisional_book_chapters(tmp_path: Path) -> None:
    root = tmp_path / "manga109"
    (root / "annotations").mkdir(parents=True)
    (root / "annotations" / "Book.xml").write_text(
        '<book><pages><page index="1" width="100" height="100">'
        '<text id="b" xmin="60" ymin="10" xmax="90" ymax="20">第二句</text>'
        '<text id="a" xmin="10" ymin="10" xmax="40" ymax="20">第一句</text>'
        '</page></pages></book>', encoding="utf-8"
    )
    records = extract("manga109", root)
    assert len(records) == 1
    assert records[0]["chapter_id_source"] == "xml_book_as_provisional_chapter"
    assert records[0]["pages"][0]["ocr_text"] == "第二句 第一句"
    assert records[0]["summary"] is None
    assert "<ocr>" in records[0]["prompt"]


def test_mangazero_reads_existing_dialog_ocr(tmp_path: Path) -> None:
    root = tmp_path / "raw"
    (root / "pages" / "0").mkdir(parents=True)
    annotation = root / "pages" / "0" / "annotation.json"
    annotation.write_text(json.dumps({
        "image_path": "work/chapter/0001.jpg",
        "frames": [{"dialogs": [{"id": "d1", "text": "hello"}]}],
    }), encoding="utf-8")
    (root / "manifest.jsonl").write_text(json.dumps({
        "annotation_path": "pages/0/annotation.json",
    }) + "\n", encoding="utf-8")
    records = extract("mangazero", root)
    assert records[0]["work_id"] == "work"
    assert records[0]["chapter_id"] == "chapter"
    assert records[0]["ocr_entry_count"] == 1


def test_openai_chat_completions_adapter_uses_model_and_prompt() -> None:
    class FakeCompletions:
        def __init__(self):
            self.kwargs = None

        def create(self, **kwargs):
            self.kwargs = kwargs
            return type("Response", (), {"choices": [type(
                "Choice", (), {"message": type("Message", (), {"content": " A synopsis. "})()}
            )()]})()

    completions = FakeCompletions()
    fake_client = type("Client", (), {
        "chat": type("Chat", (), {"completions": completions})(),
    })()
    client = OpenAIChapterSummaryClient(api_key="test-key", client=fake_client, model="test-model")
    assert client.summarize("chapter OCR", chapter_id="c1", metadata={}) == "A synopsis."
    assert completions.kwargs["model"] == "test-model"
    assert completions.kwargs["messages"][1]["content"] == "chapter OCR"


def test_openai_client_reads_key_from_environment(monkeypatch) -> None:
    monkeypatch.setenv("TEST_OPENAI_KEY", "test-key")
    client = make_openai_client(api_key_env="TEST_OPENAI_KEY", client=object())
    assert client.model == "gpt-4o-mini"
    assert DEFAULT_API_BASE_URL == "https://api.example.invalid/v1"


def test_openai_client_requires_environment_key(monkeypatch) -> None:
    monkeypatch.delenv("MISSING_OPENAI_KEY", raising=False)
    try:
        make_openai_client(api_key_env="MISSING_OPENAI_KEY", client=object())
    except EnvironmentError as exc:
        assert "MISSING_OPENAI_KEY" in str(exc)
    else:
        raise AssertionError("missing API key should fail before network access")


def test_write_records_writes_provenance(tmp_path: Path) -> None:
    output = write_records([], tmp_path, "comix", Path("raw"))
    assert output.name == "comix_chapter_context.jsonl"
    metadata = json.loads((tmp_path / "comix_chapter_context.meta.json").read_text())
    assert metadata["api_implemented"] is True
