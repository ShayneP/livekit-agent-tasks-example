<a href="https://livekit.io/">
  <img src="./.github/assets/livekit-mark.png" alt="LiveKit logo" width="100" height="100">
</a>

# Candidate Screening Tasks Demo

This project demonstrates how to drive a structured hiring screen by chaining **LiveKit Agent Tasks**. A single intake agent guides the conversation while delegating each requirement check to a purpose-built task that returns a typed result. When every task succeeds, the agent summarizes the candidate; if any task fails, the agent gracefully ends the call.

The implementation lives in `src/agent.py` and is meant to be read alongside the [Workflows documentation](https://docs.livekit.io/agents/build/workflows/).

## Workflow Highlights
- Gated screening flow for a field sales role, powered by `AgentTask` subclasses.
- Typed session state recorded in `CandidateScreeningState` so downstream systems can inspect results.
- Shared `chat_ctx` keeps the conversation coherent as control hops between tasks and the primary agent.
- Built-in noise cancellation, multilingual STT, and GPT-4o-mini LLM orchestration to keep the focus on workflow design.

## Task-by-Task Breakdown
Each requirement is encapsulated in its own task class. Tasks greet the candidate, collect the needed signal, then call `complete(...)` with a meaningful return type.

| Task | Returns | What it checks |
|------|---------|----------------|
| `VehicleCheckTask` | `bool` | Confirms the candidate has reliable access to a personal car. |
| `LocationCheckTask` | `bool` | Verifies they can commute to the configured work area. |
| `HoursCommitmentTask` | `bool` | Ensures weekly hour commitments align with expectations. |
| `StartDateTask` | `bool` | Tests whether the candidate can begin within the hiring window. |
| `FaceToFaceComfortTask` | `bool` | Confirms comfort with in-person meetings. |
| `SalesExperienceTask` | `float` | Captures years of direct sales experience. |
| `TotalExperienceTask` | `float` | Collects overall professional experience. |

The final two tasks demonstrate how to gather structured numeric answers while still letting the LLM converse naturally.

## How Orchestration Works
The `Assistant` agent (see `src/agent.py:137`) starts the session with a short intro, then awaits each task in sequence. Results are written into the shared `CandidateScreeningState`, allowing downstream logic to respond immediately:

```python
state.has_personal_car = await VehicleCheckTask(chat_ctx=self.chat_ctx)
...
if not state.has_personal_car:
    await self._end_due_to_requirement("personal vehicle requirement")
    return
```

Because tasks return native Python values, the agent can branch without parsing free-form text. If any requirement fails, `_end_due_to_requirement(...)` sends a tailored message and closes the session. When all checks succeed, the agent summarizes the collected numbers and promises next steps.

Metrics collection, voice pipeline configuration, and turn detection are wired up in `entrypoint(...)`, illustrating how task-centric flows live inside a standard `AgentSession`.

## Run It Yourself

1. **Install dependencies**
   ```console
   uv sync
   ```

2. **Configure credentials** – copy `.env.example` to `.env.local` and supply:
   - `LIVEKIT_URL`, `LIVEKIT_API_KEY`, `LIVEKIT_API_SECRET`
   - `OPENAI_API_KEY` (or another supported LLM)
   - `DEEPGRAM_API_KEY` (or swap to your preferred STT engine)
   - `CARTESIA_API_KEY` (or another TTS provider)

3. **Download prerequisite models**
   ```console
   uv run python src/agent.py download-files
   ```

4. **Try the screening conversation** (text+audio in your terminal)
   ```console
   uv run python src/agent.py console
   ```

Use `uv run python src/agent.py dev` when pairing with a frontend or SIP entrypoint, and `uv run python src/agent.py start` for production runners.

## Customize the Flow
- Tweak requirement parameters (`work_area`, `weekly_hours`, `start_window_weeks`) by constructing `Assistant(...)` with new values (`src/agent.py:123`).
- Extend `CandidateScreeningState` with additional fields and create companion tasks to collect them.
- Pass a different `chat_ctx` into tasks when you want to slim prompts or omit certain history segments.
- Swap LLM, STT, or TTS plugins in `entrypoint(...)` to match your deployment environment.

## Sample Transcript
```
Agent: Thanks for taking the time today. I just need to confirm a few quick requirements for our field sales role...
Candidate: Sure, sounds good.
Agent (VehicleCheckTask): Do you have a personal vehicle you can use for client visits?
Candidate: Yes, I have my own car.
Agent: Great, that keeps things moving. Are you able to commute into the New York City territory?
...
Agent: Perfect. From what you shared, it sounds like you meet every requirement. You mentioned about 4.5 years of sales experience and 7 years overall. Our recruiting team will reach out shortly with next steps.
```

This illustrates how conversational turns can remain natural while each task enforces a hard requirement before advancing.

## Further Reading
- [Workflows overview](https://docs.livekit.io/agents/build/workflows/) – modeling complex agent flows.
- [Tasks reference](https://docs.livekit.io/reference/python/v1/livekit/agents/beta/workflows/) – API surface for prebuilt and custom tasks.
- [Testing & evaluation](https://docs.livekit.io/agents/build/testing/) – validate conversational outcomes for task-driven agents.
