# Chat (#5)

Ask about a piece of equipment; the answer cites the manual page it came from.

## How a question is answered

1. **Item.** `companion.chat.items.ItemResolver` decides which Homebox item the question is
   about, in this order: the item picked in the UI (or the item page), an item named in the
   question, then the item the conversation is already about. Names match by token, tolerant
   of plurals and small typos ("mowers", "tracter"); manufacturer, model number and asset id
   also count. If two items match equally ("tractor" with two tractors), the UI asks which one.
   The item list is cached for 60 s.
2. **Retrieval.** Chunks from the item's manuals first (`Retriever.search(item_id=...)`); if
   none match, all manuals, with a notice saying so.
3. **Prompt.** A fixed system prompt, then a second system block with the item's facts
   (manufacturer, model, serial, purchase date when Homebox provides it, location) and its
   maintenance history (completed entries newest first, then scheduled ones). Both blocks are
   marked for prompt caching, so follow-up questions about the same item reuse the prefix.
4. **Answer.** With Claude (`companion/llm/anthropic.py`), the chunks go in as
   `search_result` blocks with citations enabled. Each citation names the search result it
   cites; it becomes a numbered marker `[n]` and a source link
   `/manuals/{attachment_id}.pdf#page=N` labelled with the manual's title from Homebox.
   Other `LLM` implementations get numbered excerpts and are asked to cite `[n]` themselves.
   If there are no chunks and no item, the model is not called.

## Streaming and history

`POST /chat` returns the question and an answer placeholder; `static/chat.js` opens an
EventSource on `GET /chat/stream/{turn_id}` and appends `delta` events, then swaps in the
`done` event's server-rendered HTML (escaped text, citation links, sources list). Each turn
can be streamed once.

History is per browser (`companion_chat` cookie, HTTP-only) and kept in memory, last 20
messages, up to 500 sessions; it is lost on restart. "New conversation" clears it.

## Claude settings (`LLM_*`)

| Variable | Default | Meaning |
|---|---|---|
| `LLM_PROVIDER` | `anthropic` | `openai_compat` comes with #4 |
| `LLM_MODEL` | `claude-opus-5-5` | |
| `LLM_CHAT_EFFORT` | `low` | `output_config.effort` for chat |
| `LLM_STRUCTURED_EFFORT` | `high` | effort for `LLM.structured` (extraction, #6) |
| `LLM_FALLBACKS` | `true` | server-side refusal fallbacks (`fallbacks: "default"`, beta `server-side-fallback-2026-07-01`) |
| `ANTHROPIC_API_KEY` / `LLM_API_KEY` | | without either, the SDK uses an `ant auth login` profile |

If the model (and its fallback) declines, the partial answer is discarded and the chat says
so. `LLM.structured` uses `messages.parse` with the Pydantic schema; it raises
`LLMRefusalError` on a refusal.

## Item page

`/item/{asset_id}` (asset id as printed on Homebox labels, leading zeros optional; an item id
also works) shows the item's facts, "Open manual" buttons for its `manual` attachments, the
blocks from #8 (`partials/next_maintenance.html`, `partials/item_actions.html`) and the
chat with the item preselected. It is laid out for phones, since QR labels open it.
