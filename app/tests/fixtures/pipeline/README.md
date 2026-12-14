# Sanitized parser sample

`unclosed_head.html` is an authored, sanitized sample. Its expected parsed text,
accession, labeled chunk boundaries, and chunk text are stored in
`unclosed_head.golden.json` and reviewed against the source fixture.

From the `app/` directory, regenerate the golden after an intentional parser or
chunking change with:

```powershell
python -m sec_rag.pipeline.golden
```

Review the resulting diff against `unclosed_head.html` before accepting it.
