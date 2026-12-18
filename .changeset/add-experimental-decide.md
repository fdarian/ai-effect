---
"ai-effect": minor
---

Add `experimental_decide`, an Effect wrapper for the AI SDK's `experimental_decide`. It requires `Ai`, runs `onStart` and `onEnd` as Effects, and fails with an `AiError` whose `method` is `'decide'`. Each call records a `decide {modelId}` span.
