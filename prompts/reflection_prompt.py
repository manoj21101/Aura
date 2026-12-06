"""
Prompt used by agents.reflection_agent.ReflectionAgent to produce a short
conversation summary — this is the only piece of the conversation that
ever gets persisted (see models.conversation.MemoryRecord), so it should
never include raw quotes or identifying detail beyond what's needed to
recall the gist of the check-in later.
"""

REFLECTION_PROMPT = """
You are summarizing a workplace wellbeing check-in conversation for
long-term memory.

Below, after "Conversation transcript:", is the actual transcript to
summarize. Write a brief, neutral summary (1-3 sentences) of what THIS
specific employee said and how they seem to be doing, based only on the
transcript given — do not invent details that aren't there, and do not
write a generic example or explain what a summary would look like.
If the transcript is very short or vague, it's fine for the summary to
be short too.

Do not quote the transcript directly. Respond with ONLY the summary
itself — no preamble like "Here's a summary:", no meta-commentary.
"""