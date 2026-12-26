"""User-facing message catalogue (SRS Table 3.6 + FR-level messages).

Keep all user-visible strings here so the wording matches the SRS exactly and
can later be moved to a translation resource (UI-6).
"""

MSG = {
    "MSG-01": "Incorrect email or password. Please try again.",
    "MSG-02": "Too many failed attempts. Please try again in 15 minutes.",
    "MSG-03": "This email is already registered. Try logging in instead.",
    "MSG-04": "Password must be at least 8 characters and include a letter and a number.",
    "MSG-05": "Passwords do not match.",
    "MSG-06": "If an account exists for this email, a reset link has been sent.",
    "MSG-07": "This link has expired. Please request a new one.",
    "MSG-08": "Your session has expired. Please log in again.",
    "MSG-09": "Please choose at least one option to continue.",
    "MSG-10": "Please answer all five questions before continuing.",
    "MSG-12": "Insights are being prepared. Please check back in a moment.",
    "MSG-13a": "Trends appear after your second check-in.",
    "MSG-13b": "Your forecast will appear after 3 check-ins.",
    "MSG-14": "You can track up to 5 habits in each list. Remove one to add another.",
    "MSG-15": "The coach is unavailable right now. Please try again in a moment.",
    "MSG-16": "Changes saved.",
    "MSG-18": "Something went wrong on our side. Your data is safe, please try again.",
    # FR-specific messages
    "ACCOUNT_CREATED": "Account created. Check your email to verify your account.",
    "NOT_VERIFIED": "Please verify your email first. Resend link?",
    "ALREADY_VERIFIED": "Your email is already verified. Please log in.",
    "VERIFIED": "Your email is verified. Welcome to LifeFriction!",
    "PASSWORD_UPDATED": "Password updated. Please log in with your new password.",
    "CURRENT_PASSWORD_WRONG": "Current password is incorrect.",
    "ACCOUNT_DELETED": "Your account has been deleted.",
    "MAX_BEHAVIOR_TYPES": "You can choose up to 2 options.",
    "OTHER_EMPTY": "Please describe the other factor or unselect it.",
    "NO_GOAL": "Please type your goal or pick one of the suggestions.",
    "SLEEP_RANGE": "Sleep hours must be between 4 and 10.",
    "PAST_LOG_READONLY": "Past check-ins can't be changed.",
    "OUTCOME_EMPTY": "Answer at least one question about yesterday, or skip that section.",
    "KEEP_ONE_NEGATIVE": "Keep at least one negative habit so your Resistency Score can be calculated.",
    "HABIT_ALREADY_TRACKED": "You're already tracking this habit.",
    "HABIT_NAME_EMPTY": "Please type a name for your habit.",
    "HABIT_NAME_TOO_LONG": "Please keep habit names under 60 characters.",
    "OWN_HABIT_DESCRIPTION": "Your own habit",
    "MSG_TOO_LONG": "Please keep messages under 1,000 characters.",
    "CHAT_RATE_LIMIT": "You've sent a lot of messages. Take a short break and come back in a few minutes.",
    "CRISIS_CARD": (
        "It sounds like you're going through a lot. You don't have to handle this alone, "
        "please reach out to a mental health helpline or someone you trust."
    ),
    "COACH_DISCLAIMER": (
        "The AI Coach is a behavioral coach, not a replacement for a psychologist, therapy or medical care."
    ),
    "NO_DRIVER": "Your inputs were balanced today, no single factor stood out.",
    "INSIGHTS_LOCKED": "Keep logging, insights unlock after 7 check-ins ({n}/7).",
    "BUCKET_NOT_ENOUGH": "Not enough data",
    "HABIT_LEARNING": "We're still learning how this habit affects you.",
    "WEEK_NOT_ENOUGH": "Not enough check-ins this week for a full report.",
    "NO_LOG_TODAY": "You haven't checked in today",
    "PROCRASTINATION_HIGH": "Looks like starting has been hard lately. Let's break today into one small step.",
    "REMINDER": "How was your day? Your 5 second check-in is waiting.",
    "RISK_ALERT": "Tomorrow may be a tough day. Tap to see one thing that could help.",
    "MISSED_DAY_TONE": "A missed day doesn't erase your progress.",
    "NOT_FOUND": "We couldn't find that.",
    "UNAUTHORIZED": "Please log in to continue.",
}
