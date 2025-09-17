import logging
from dataclasses import dataclass

from dotenv import load_dotenv
from livekit.agents import (
    NOT_GIVEN,
    Agent,
    AgentFalseInterruptionEvent,
    AgentSession,
    AgentTask,
    JobContext,
    JobProcess,
    MetricsCollectedEvent,
    RoomInputOptions,
    RunContext,
    WorkerOptions,
    cli,
    metrics,
)
from livekit.agents.llm import function_tool
from livekit.plugins import cartesia, deepgram, noise_cancellation, openai, silero
from livekit.plugins.turn_detector.multilingual import MultilingualModel

logger = logging.getLogger("agent")

load_dotenv(".env.local")


@dataclass
class CandidateScreeningState:
    has_personal_car: bool | None = None
    can_travel_to_work_area: bool | None = None
    can_commit_full_time: bool | None = None
    can_start_within_window: bool | None = None
    comfortable_in_person: bool | None = None
    sales_experience_years: float | None = None
    total_experience_years: float | None = None
    disqualification_reason: str | None = None


class VehicleCheckTask(AgentTask[bool]):
    def __init__(self, *, chat_ctx=None) -> None:
        super().__init__(
            instructions="""
            Confirm the candidate has reliable access to a personal car (not ride shares, bikes, or public transit).
            Ask directly and clarify if the answer is vague. Only accept a confident yes when they state they own or have routine access to a car they can use for work.
            When you are confident in the outcome, call confirm_personal_vehicle if they qualify or deny_personal_vehicle if they do not.
            """,
            chat_ctx=chat_ctx,
        )

    async def on_enter(self) -> None:
        await self.session.generate_reply(
            instructions="Explain that the field sales role requires a personal car and ask if they have reliable access to one."
        )

    @function_tool()
    async def confirm_personal_vehicle(self, context: RunContext, notes: str | None = None) -> None:
        """Use this when the candidate clearly confirms they have a personal car they can use for work."""

        self.complete(True)

    @function_tool()
    async def deny_personal_vehicle(self, context: RunContext, notes: str | None = None) -> None:
        """Use this when the candidate cannot provide a personal car for work."""

        self.complete(False)


class LocationCheckTask(AgentTask[bool]):
    def __init__(self, *, work_area: str, chat_ctx=None) -> None:
        self._work_area = work_area
        super().__init__(
            instructions=f"""
            Determine whether the candidate can reliably travel to {work_area} for work.
            Clarify transportation time or distance concerns if needed.
            Only confirm success if they explicitly state they can cover the travel. If they decline or cannot commit, mark the task as failed.
            Use confirm_travel_ready when they can travel or deny_travel_ready when they cannot.
            """,
            chat_ctx=chat_ctx,
        )

    async def on_enter(self) -> None:
        await self.session.generate_reply(
            instructions=f"Ask whether they can comfortably commute to {self._work_area} whenever the role requires it."
        )

    @function_tool()
    async def confirm_travel_ready(self, context: RunContext, notes: str | None = None) -> None:
        """Use this when the candidate confirms they can travel to the assigned work area."""

        self.complete(True)

    @function_tool()
    async def deny_travel_ready(self, context: RunContext, notes: str | None = None) -> None:
        """Use this when the candidate cannot commit to traveling to the assigned work area."""

        self.complete(False)


class HoursCommitmentTask(AgentTask[bool]):
    def __init__(self, *, weekly_hours: int, chat_ctx=None) -> None:
        self._weekly_hours = weekly_hours
        super().__init__(
            instructions=f"""
            Verify the candidate can commit to approximately {weekly_hours} hours of work each week.
            Ask about their availability and confirm they are willing to maintain that weekly commitment.
            Use confirm_hours_commitment if they can commit, otherwise use deny_hours_commitment.
            """,
            chat_ctx=chat_ctx,
        )

    async def on_enter(self) -> None:
        await self.session.generate_reply(
            instructions=f"Confirm they can dedicate about {self._weekly_hours} hours each week to this role."
        )

    @function_tool()
    async def confirm_hours_commitment(self, context: RunContext, notes: str | None = None) -> None:
        """Use this when they state they can work the required hours each week."""

        self.complete(True)

    @function_tool()
    async def deny_hours_commitment(self, context: RunContext, notes: str | None = None) -> None:
        """Use this when they cannot commit to the required weekly hours."""

        self.complete(False)


class StartDateTask(AgentTask[bool]):
    def __init__(self, *, start_window_weeks: int, chat_ctx=None) -> None:
        self._start_window_weeks = start_window_weeks
        super().__init__(
            instructions=f"""
            Confirm the candidate can start within {start_window_weeks} weeks from today.
            Ask for their earliest availability. If they mention a timeframe, decide if it fits within {start_window_weeks} weeks.
            When they can start within the window, call confirm_start_window. If they cannot, call deny_start_window.
            """,
            chat_ctx=chat_ctx,
        )

    async def on_enter(self) -> None:
        await self.session.generate_reply(
            instructions=f"Ask when they could start and ensure it is within {self._start_window_weeks} weeks from today."
        )

    @function_tool()
    async def confirm_start_window(
        self, context: RunContext, stated_timing: str | None = None
    ) -> None:
        """Use this when the candidate can start within the required window. Include their stated timing if helpful."""

        self.complete(True)

    @function_tool()
    async def deny_start_window(
        self, context: RunContext, stated_timing: str | None = None
    ) -> None:
        """Use this when the candidate cannot start within the required window."""

        self.complete(False)


class FaceToFaceComfortTask(AgentTask[bool]):
    def __init__(self, *, chat_ctx=None) -> None:
        super().__init__(
            instructions="""
            Make sure the candidate is comfortable handling in-person business meetings.
            Ask directly, clarify any hesitation, and record a failure if they seem unwilling to attend in-person meetings.
            Use confirm_in_person_ok if they are comfortable, otherwise use deny_in_person_ok.
            """,
            chat_ctx=chat_ctx,
        )

    async def on_enter(self) -> None:
        await self.session.generate_reply(
            instructions="Ask whether they are comfortable conducting in-person business meetings with clients."
        )

    @function_tool()
    async def confirm_in_person_ok(self, context: RunContext, notes: str | None = None) -> None:
        """Use this when they are clearly comfortable with in-person meetings."""

        self.complete(True)

    @function_tool()
    async def deny_in_person_ok(self, context: RunContext, notes: str | None = None) -> None:
        """Use this when they are unwilling or unable to do in-person meetings."""

        self.complete(False)


class SalesExperienceTask(AgentTask[float]):
    def __init__(self, *, chat_ctx=None) -> None:
        super().__init__(
            instructions="""
            Collect the candidate's years of direct sales experience. Convert phrases like 'about five years' into a numeric value (decimals allowed).
            Ask follow-up questions if the answer is unclear. Once you have a number, provide it via record_sales_experience.
            """,
            chat_ctx=chat_ctx,
        )

    async def on_enter(self) -> None:
        await self.session.generate_reply(
            instructions="Ask how many years of direct sales experience they have, allowing for approximate answers."
        )

    @function_tool()
    async def record_sales_experience(
        self, context: RunContext, years: float, notes: str | None = None
    ) -> None:
        """Use this when you have the candidate's sales experience in years."""

        self.complete(round(max(years, 0.0), 2))


class TotalExperienceTask(AgentTask[float]):
    def __init__(self, *, chat_ctx=None) -> None:
        super().__init__(
            instructions="""
            Collect the candidate's total years of professional work experience. Convert narrative answers into a numeric value.
            Clarify if they give ranges or partial information. Provide the numeric result through record_total_experience.
            """,
            chat_ctx=chat_ctx,
        )

    async def on_enter(self) -> None:
        await self.session.generate_reply(
            instructions="Ask for their total years of professional work experience across all roles."
        )

    @function_tool()
    async def record_total_experience(
        self, context: RunContext, years: float, notes: str | None = None
    ) -> None:
        """Use this when you have the candidate's total work experience in years."""

        self.complete(round(max(years, 0.0), 2))


class Assistant(Agent):
    def __init__(
        self,
        *,
        work_area: str = "New York City",
        weekly_hours: int = 40,
        start_window_weeks: int = 2,
    ) -> None:
        self.work_area = work_area
        self.weekly_hours = weekly_hours
        self.start_window_weeks = start_window_weeks
        super().__init__(
            instructions=(
                "You are an upbeat recruiting intake specialist conducting a short screening for a field sales role. "
                "Guide the candidate through the required checks one at a time, keeping the tone professional, efficient, and encouraging. "
                "Ask follow-up questions whenever a response is unclear before making a decision."
            ),
        )

    async def on_enter(self) -> None:
        state: CandidateScreeningState = self.session.userdata
        await self.session.generate_reply(
            instructions=(
                "Warmly greet the candidate, explain that you will confirm a few requirements for the field sales position, "
                "and let them know it will only take a couple of minutes."
            )
        )

        # Personal vehicle requirement
        state.has_personal_car = await VehicleCheckTask(chat_ctx=self.chat_ctx)
        if not state.has_personal_car:
            state.disqualification_reason = "personal vehicle requirement"
            await self._end_due_to_requirement("personal vehicle requirement")
            return

        # Travel requirement
        state.can_travel_to_work_area = await LocationCheckTask(
            work_area=self.work_area,
            chat_ctx=self.chat_ctx,
        )
        if not state.can_travel_to_work_area:
            state.disqualification_reason = "travel requirement"
            await self._end_due_to_requirement("ability to travel to the assigned territory")
            return

        # Weekly hours commitment requirement
        state.can_commit_full_time = await HoursCommitmentTask(
            weekly_hours=self.weekly_hours,
            chat_ctx=self.chat_ctx,
        )
        if not state.can_commit_full_time:
            state.disqualification_reason = "weekly hours commitment"
            await self._end_due_to_requirement("ability to commit the required weekly hours")
            return

        # Start date window requirement
        state.can_start_within_window = await StartDateTask(
            start_window_weeks=self.start_window_weeks,
            chat_ctx=self.chat_ctx,
        )
        if not state.can_start_within_window:
            state.disqualification_reason = "start date window"
            await self._end_due_to_requirement(
                f"availability to start within {self.start_window_weeks} weeks"
            )
            return

        # In-person meeting comfort requirement
        state.comfortable_in_person = await FaceToFaceComfortTask(chat_ctx=self.chat_ctx)
        if not state.comfortable_in_person:
            state.disqualification_reason = "in-person meeting comfort"
            await self._end_due_to_requirement("comfort with in-person business meetings")
            return

        # Sales experience requirement
        state.sales_experience_years = await SalesExperienceTask(chat_ctx=self.chat_ctx)

        # Total experience requirement
        state.total_experience_years = await TotalExperienceTask(chat_ctx=self.chat_ctx)

        await self.session.generate_reply(
            instructions=(
                "Thank them for completing the screening, confirm they meet all requirements, and summarize their experience. "
                f"Note that they reported approximately {self._format_years(state.sales_experience_years)} years of sales experience "
                f"and {self._format_years(state.total_experience_years)} years overall. "
                "Let them know the recruiting team will reach out with next steps."
            )
        )

    async def _end_due_to_requirement(self, requirement: str) -> None:
        await self.session.generate_reply(
            instructions=(
                "Thank the candidate for their time but explain that you cannot proceed because they do not meet the "
                f"{requirement}. Be empathetic, keep the tone respectful, and wish them well."
            )
        )
        await self.session.aclose()

    @staticmethod
    def _format_years(value: float | None) -> str:
        if value is None:
            return "not provided"
        rounded = round(value, 2)
        whole = round(rounded)
        if abs(rounded - whole) < 0.05:
            return str(int(whole))
        return f"{rounded:.2f}"


def prewarm(proc: JobProcess):
    proc.userdata["vad"] = silero.VAD.load()


async def entrypoint(ctx: JobContext):
    ctx.log_context_fields = {
        "room": ctx.room.name,
    }

    session = AgentSession[CandidateScreeningState](
        userdata=CandidateScreeningState(),
        llm=openai.LLM(model="gpt-4o-mini"),
        stt=deepgram.STT(model="nova-3", language="multi"),
        tts=cartesia.TTS(voice="6f84f4b8-58a2-430c-8c79-688dad597532"),
        turn_detection=MultilingualModel(),
        vad=ctx.proc.userdata["vad"],
        preemptive_generation=True,
    )

    @session.on("agent_false_interruption")
    def _on_agent_false_interruption(ev: AgentFalseInterruptionEvent):
        logger.info("false positive interruption, resuming")
        session.generate_reply(instructions=ev.extra_instructions or NOT_GIVEN)

    usage_collector = metrics.UsageCollector()

    @session.on("metrics_collected")
    def _on_metrics_collected(ev: MetricsCollectedEvent):
        metrics.log_metrics(ev.metrics)
        usage_collector.collect(ev.metrics)

    async def log_usage():
        summary = usage_collector.get_summary()
        logger.info(f"Usage: {summary}")

    ctx.add_shutdown_callback(log_usage)

    await session.start(
        agent=Assistant(),
        room=ctx.room,
        room_input_options=RoomInputOptions(
            noise_cancellation=noise_cancellation.BVC(),
        ),
    )

    await ctx.connect()


if __name__ == "__main__":
    cli.run_app(WorkerOptions(entrypoint_fnc=entrypoint, prewarm_fnc=prewarm))
