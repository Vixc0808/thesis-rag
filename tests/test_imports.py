def test_core_modules_import():
    from app.core import chain, config, embedder, llm, loaders, retriever, schema, splitter, store

    assert callable(splitter.split_text)
    assert callable(loaders.load_document)
    assert callable(config.get_settings)
    assert callable(chain.build_messages)
    assert callable(llm.build_backend)
    assert embedder.Embedder is not None
    assert store.ChromaStore is not None
    assert retriever.Retriever is not None
    assert schema.Retrieved is not None


def test_api_app_import():
    from app.api.main import app

    assert app.title
