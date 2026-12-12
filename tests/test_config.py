from companion.config import LLMProvider, Settings


def test_env_prefixes(monkeypatch, tmp_path):
    monkeypatch.setenv("COMPANION_DATA_DIR", str(tmp_path))
    monkeypatch.setenv("HOMEBOX_URL", "http://homebox:7745")
    monkeypatch.setenv("HOMEBOX_USERNAME", "companion@example.com")
    monkeypatch.setenv("ANTHROPIC_API_KEY", "sk-test")
    monkeypatch.setenv("LLM_PROVIDER", "openai_compat")
    monkeypatch.setenv("CALENDAR_TIMEZONE", "America/Chicago")
    s = Settings()
    assert s.data_dir == tmp_path
    assert s.homebox.url == "http://homebox:7745"
    assert s.homebox.username == "companion@example.com"
    assert s.llm.api_key.get_secret_value() == "sk-test"
    assert s.llm.provider is LLMProvider.openai_compat
    assert s.calendar.timezone == "America/Chicago"


def test_defaults():
    s = Settings()
    assert s.llm.provider is LLMProvider.anthropic
    assert s.llm.model == "claude-opus-5-5"
    assert s.retrieval_backend == "sqlite_vec"
    assert s.embedding.parser == "docling"


def test_reads_dotenv(tmp_path):
    (tmp_path / ".env").write_text("HOMEBOX_URL=http://from-dotenv\nLLM_MODEL=other\n")
    s = Settings()  # conftest chdir'd into tmp_path
    assert s.homebox.url == "http://from-dotenv"
    assert s.llm.model == "other"
