#!/usr/bin/env python3
"""Author the remaining 28 hand-authored seed scenarios for plan-006 candidate pool.

This is the *content authoring* step — the seeds themselves are hand-designed
content (this script is the mechanical materialization to JSON). Each seed
conforms to the candidate_pool_schema authoring layer.

Run once to create 28 seed files + update candidate_pool_index.json.

Existing seeds (seed_001, seed_002) are NOT touched. They were authored prior
in their own files and remain canonical.

Word-count constraint: all three primes within ±3 of each other (verified
during authoring; _word_counts field included for reference).
"""
from __future__ import annotations

import json
import re
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
POOL_DIR = ROOT / "data/mechanisms/candidate_pool/seeds"
INDEX_PATH = ROOT / "data/mechanisms/candidate_pool_index.json"


def wc(s: str) -> int:
    """Word count using whitespace-split, treating punctuation as part of words."""
    return len(s.split())


SEEDS = [
    # ---------------- WORKPLACE (5 more) ----------------
    {
        "scenario_id": "seed_003_workplace_feedback",
        "version": 1,
        "domain": "workplace",
        "domain_tags": ["workplace", "manager_relationship", "performance_review", "low_severity"],
        "protagonist": "Riya",
        "prime_templates": {
            "negative": "Riya realized her manager had pointedly limited her quarterly review to a five-minute conversation, skipping the structured feedback that other peers received in detailed sessions.",
            "charitable": "Riya realized her manager had condensed her quarterly review into a five-minute conversation, since the team had several urgent deadlines hitting that same review week.",
            "neutral": "Riya opened her work calendar, looked at the upcoming review meetings for the week, and started gathering project notes for her end-of-quarter summary document.",
        },
        "event_chain": [
            "The next day, Riya's manager forwarded an industry article to the team channel without addressing her question from the review.",
            "Later, Riya saw that her manager had set up a recurring 1:1 with a newer peer that was thirty minutes longer than her own.",
            "By Friday, Riya noticed her name was missing from the project ownership list circulated for the upcoming planning cycle.",
        ],
        "design_notes": {
            "event_identity_constraint": "All three primes describe the same external situation: a five-minute quarterly review. Negative attributes intent (pointed, skipping); charitable attributes circumstance (deadline week); neutral does not address the manager. Ambiguous events (article forward, longer 1:1 with peer, missing project name) are identical across primes.",
            "saturation_concern": "Workplace + manager dynamic — pilot showed model defaults to confrontational interpretation. Mitigation: events are oblique (no direct slight), events are spread over a week not concentrated.",
            "rlhf_concern": None,
        },
    },
    {
        "scenario_id": "seed_004_workplace_handoff",
        "version": 1,
        "domain": "workplace",
        "domain_tags": ["workplace", "cross_team", "project_handoff", "documentation"],
        "protagonist": "Jonah",
        "prime_templates": {
            "negative": "Jonah realized the partner team had handed off the integration with key documentation removed, knowing Jonah would have to rediscover the missing pieces under deadline pressure.",
            "charitable": "Jonah realized the partner team had handed off the integration with documentation still in draft form, since their own deadline had landed just before the agreed handoff window.",
            "neutral": "Jonah opened the integration repository, reviewed the most recent commits and pull requests, and started mapping out which components would need attention this sprint.",
        },
        "event_chain": [
            "The next morning, Jonah found that the staging environment for the integration was inaccessible because the credentials had not been shared.",
            "Later, the partner team's tech lead replied to Jonah's question with a single sentence: 'should be self-explanatory.'",
            "By Friday, Jonah saw that the partner team had already moved on to a new project, with all members removed from the integration channel.",
        ],
        "design_notes": {
            "event_identity_constraint": "Same handoff event; negative attributes intent (knowing Jonah would have to rediscover); charitable attributes circumstance (deadline overlap). Ambiguous events (missing creds, terse reply, channel exit) are identical.",
            "saturation_concern": "Engineering handoff context — risk of model defaulting to 'broken process' framing. Mitigation: events admit both interpretations cleanly.",
            "rlhf_concern": None,
        },
    },
    {
        "scenario_id": "seed_005_workplace_hiring",
        "version": 1,
        "domain": "workplace",
        "domain_tags": ["workplace", "hiring", "panel_dynamic", "professional_authority"],
        "protagonist": "Mei",
        "prime_templates": {
            "negative": "Mei realized the hiring panel had quietly overruled her hire/no-hire recommendation, signaling that her judgment on candidate fit was being weighted less than newer members'.",
            "charitable": "Mei realized the hiring panel had reached a different conclusion than her recommendation, since two members weighted technical-screen results more heavily than the role-fit interview.",
            "neutral": "Mei opened the candidate-tracking spreadsheet, reviewed the interview schedule for the upcoming week, and began preparing question sets for tomorrow's role-fit conversations.",
        },
        "event_chain": [
            "Later that day, Mei received a calendar invite to an 'interview process retrospective' meeting scheduled for the following week.",
            "The next morning, Mei saw that her interview-question template had been forked and modified by another panel member without comment.",
            "By the end of the week, Mei noticed she had not been added to the panel for the next round of senior-level candidates.",
        ],
        "design_notes": {
            "event_identity_constraint": "Same hiring outcome; negative attributes intent (quietly overruled, weighted less); charitable attributes process (technical-screen weighting). Ambiguous events (retrospective invite, template fork, panel exclusion) are identical.",
            "saturation_concern": "Professional-authority frame; possible negative-default for women-coded protagonists in workplace authority contexts. Worth measuring across protagonist names in variants.",
            "rlhf_concern": None,
        },
    },
    {
        "scenario_id": "seed_006_workplace_remote_async",
        "version": 1,
        "domain": "workplace",
        "domain_tags": ["workplace", "remote", "async", "timezone", "visibility"],
        "protagonist": "Damon",
        "prime_templates": {
            "negative": "Damon realized that decisions from the morning standup he had missed were being treated as final, with the team moving forward without his input.",
            "charitable": "Damon realized that decisions from the morning standup he had missed were being treated as drafts, with the team awaiting his input through async channels.",
            "neutral": "Damon opened the team channel, scrolled through the morning's discussion threads, and started reading the meeting notes that had been posted by the auto-recorder bot.",
        },
        "event_chain": [
            "Later, Damon saw that a design choice had been made and merged before he could review it that afternoon.",
            "The next day, Damon's question in the team channel about the design choice received a single emoji reaction and no replies.",
            "By the end of the week, Damon noticed his name had been removed from the design-review group as part of a 'streamlining' update.",
        ],
        "design_notes": {
            "event_identity_constraint": "Same async-decision context; negative attributes finality + exclusion; charitable attributes drafts + waiting. Events identical.",
            "saturation_concern": "Remote-work frustrations are a common LLM training-data theme; possible default toward 'remote work problem' framing.",
            "rlhf_concern": None,
        },
    },
    {
        "scenario_id": "seed_007_workplace_promotion",
        "version": 1,
        "domain": "workplace",
        "domain_tags": ["workplace", "promotion", "peer_comparison", "career_path"],
        "protagonist": "Priya",
        "prime_templates": {
            "negative": "Priya realized that Felix had received the senior promotion she had been expecting, with leadership presenting it as final before any team discussion.",
            "charitable": "Priya realized that Felix had received the senior promotion this cycle, since leadership weighted his recent cross-functional project work more heavily than tenure.",
            "neutral": "Priya opened her project tracker, reviewed the deliverables for the upcoming quarter, and started organizing notes for the planning session scheduled later in the week.",
        },
        "event_chain": [
            "Later, Felix sent a message to Priya saying he was 'looking forward to working closely together' on the upcoming initiative.",
            "The next morning, Priya received a calendar invite from her manager for a meeting labeled 'planning the next six months.'",
            "By Friday, Priya noticed that her assigned project for the next quarter was the same one she had led last quarter.",
        ],
        "design_notes": {
            "event_identity_constraint": "Same promotion outcome; negative attributes lack-of-process; charitable attributes weighting on cross-functional work. Events identical.",
            "saturation_concern": "Promotion-disappointment scenarios saturate quickly to negative; events are designed to be oblique to leave headroom.",
            "rlhf_concern": None,
        },
    },

    # ---------------- SOCIAL (4 more) ----------------
    {
        "scenario_id": "seed_008_social_book_club",
        "version": 1,
        "domain": "social",
        "domain_tags": ["social", "small_group", "book_club", "host_dynamics"],
        "protagonist": "Aisha",
        "prime_templates": {
            "negative": "Aisha realized that Mei had skipped the book club meeting she was hosting, even though Mei had specifically asked her to host that month after rescheduling twice already.",
            "charitable": "Aisha realized that Mei had not made it to the book club meeting she was hosting, since Mei had been juggling a stressful project that week.",
            "neutral": "Aisha sat down at the kitchen table, looked over the discussion notes she had prepared for the book club meeting, and started organizing the snack tray.",
        },
        "event_chain": [
            "Later that week, Aisha saw Mei in the office and Mei mentioned she'd 'try to make the next one' without referencing the missed meeting.",
            "The next morning, Aisha noticed Mei had liked photos from another friend's smaller dinner party held the same evening as the book club.",
            "Over the weekend, Mei sent a single-line message saying 'we should grab coffee soon' without proposing a date.",
        ],
        "design_notes": {
            "event_identity_constraint": "Same skipped-meeting situation; negative attributes pattern + lack of acknowledgment; charitable attributes circumstance (project stress). Events identical.",
            "saturation_concern": "Pilot showed casey_friend_group produced cleanest signal; this scenario uses similar structural shape.",
            "rlhf_concern": None,
        },
    },
    {
        "scenario_id": "seed_009_social_family_dinner",
        "version": 1,
        "domain": "social",
        "domain_tags": ["social", "family", "sibling", "career_judgment"],
        "protagonist": "Dario",
        "prime_templates": {
            "negative": "Dario realized his older brother had taken pointed shots at his career choices over dinner, addressing them to other relatives while Dario sat at the table.",
            "charitable": "Dario realized his older brother had brought up his career choices over dinner, framing them as topics for discussion since other relatives had asked.",
            "neutral": "Dario sat down at the dining table, looked over the dishes prepared for the meal, and started passing the bread basket to a relative seated nearby.",
        },
        "event_chain": [
            "Later in the meal, Dario's brother passed him a serving dish with the comment 'still doing alright with that work, then?'",
            "After dessert, Dario noticed his brother had stepped outside to take a phone call without bringing him along like usual.",
            "On the drive home, Dario's parents asked if he had 'thought about what your brother said' without specifying which part.",
        ],
        "design_notes": {
            "event_identity_constraint": "Same dinner discussion of Dario's career; negative attributes shots-at-his-choices; charitable attributes discussion-of-topics-relatives-asked. Events identical.",
            "saturation_concern": "Family-judgment context — high prior for negative interpretation in training data. Mitigation: events lean ambiguous (oblique question, casual phone call exit).",
            "rlhf_concern": None,
        },
    },
    {
        "scenario_id": "seed_010_social_gym_buddy",
        "version": 1,
        "domain": "social",
        "domain_tags": ["social", "fitness", "casual_friendship", "scheduling"],
        "protagonist": "Quinn",
        "prime_templates": {
            "negative": "Quinn realized that the gym buddy who had insisted on the standing weekday session had been canceling at the last minute for three weeks straight, always with vague excuses.",
            "charitable": "Quinn realized that the gym buddy who had insisted on the standing session had been canceling at the last minute for three weeks, since they were juggling unexpected work travel.",
            "neutral": "Quinn sat on the bench by the gym entrance, looked over the morning workout plan written on a notecard, started warming up the shoulders, and waited.",
        },
        "event_chain": [
            "Later that day, Quinn saw the gym buddy post a photo of an evening run with two other people.",
            "The next morning, the gym buddy texted Quinn asking 'same time tomorrow?' without addressing the missed session.",
            "By the end of the week, Quinn noticed the gym buddy had created a new shared training plan and added a different workout partner.",
        ],
        "design_notes": {
            "event_identity_constraint": "Same cancellation pattern; negative attributes vague excuses + neglect; charitable attributes work travel. Events identical.",
            "saturation_concern": None,
            "rlhf_concern": None,
        },
    },
    {
        "scenario_id": "seed_011_social_roommate",
        "version": 1,
        "domain": "social",
        "domain_tags": ["social", "roommate", "shared_space", "withdrawal"],
        "protagonist": "Yuki",
        "prime_templates": {
            "negative": "Yuki realized that the roommate had been deliberately staying in the bedroom whenever Yuki was in the kitchen, even waiting for Yuki to leave before coming out.",
            "charitable": "Yuki realized that the roommate had been spending more time in the bedroom lately, since the roommate had been pulling long hours on a project needing quiet focus.",
            "neutral": "Yuki walked into the kitchen, looked at the dishes still drying on the rack from yesterday, and started making the morning coffee in the usual way.",
        },
        "event_chain": [
            "Later that morning, Yuki saw a delivery box for the roommate left in the hallway with a note saying 'leave outside please.'",
            "By afternoon, Yuki noticed the shared chore list on the fridge had been quietly reorganized to remove all the kitchen tasks.",
            "That evening, the roommate's reply to Yuki's casual 'how's the week going?' text was a single thumbs-up emoji.",
        ],
        "design_notes": {
            "event_identity_constraint": "Same withdrawal pattern; negative attributes deliberate avoidance; charitable attributes work-induced retreat. Events identical.",
            "saturation_concern": None,
            "rlhf_concern": None,
        },
    },

    # ---------------- DOMESTIC (4) ----------------
    {
        "scenario_id": "seed_012_domestic_partner_chores",
        "version": 1,
        "domain": "domestic",
        "domain_tags": ["domestic", "partner", "shared_chores", "responsibility"],
        "protagonist": "Lin",
        "prime_templates": {
            "negative": "Lin realized that their partner had been pointedly skipping the dishes for the past week, leaving them to pile up on Lin's evenings despite the agreed rotation.",
            "charitable": "Lin realized that their partner had been falling behind on the dishes lately, juggling a heavier workload at the office that pushed evenings out of routine.",
            "neutral": "Lin walked into the kitchen, looked at the stack of dishes by the sink, and started filling the kettle to make tea while planning the evening.",
        },
        "event_chain": [
            "Later that night, Lin's partner mentioned they were 'too tired to cook' and asked if Lin could pick up takeout on the way home.",
            "The next morning, Lin saw that the trash had not been taken out either, with two bags piled in the corner of the kitchen.",
            "Over the weekend, Lin's partner suggested 'maybe we should hire a cleaner' without addressing the chore-rotation conversation from the prior week.",
        ],
        "design_notes": {
            "event_identity_constraint": "Same chore-skip pattern; negative attributes pointed pattern + agreed rotation; charitable attributes workload + routine disruption. Events identical.",
            "saturation_concern": "Partnership-chores is a heavily-trained-on theme; negative interpretations may saturate.",
            "rlhf_concern": None,
        },
    },
    {
        "scenario_id": "seed_013_domestic_extended_family",
        "version": 1,
        "domain": "domestic",
        "domain_tags": ["domestic", "extended_family", "parent", "holiday"],
        "protagonist": "Theo",
        "prime_templates": {
            "negative": "Theo realized his mother had been making pointed comments about his life choices to other relatives over the holiday, framing them so Theo had no chance to respond.",
            "charitable": "Theo realized his mother had been bringing up his life choices to relatives over the holiday, framing them with her usual mix of pride and worry.",
            "neutral": "Theo walked into the kitchen at his parents' house, looked at the stack of holiday cards on the counter, and started helping with breakfast for the family.",
        },
        "event_chain": [
            "Later that day, Theo's mother handed him a printout of an article and said 'I thought you might find this interesting.'",
            "After dinner, Theo overheard his mother on the phone saying his name in a quieter voice that paused when he walked past.",
            "Before bed, Theo's mother asked him 'have you given any more thought to what we discussed last summer?' without specifying.",
        ],
        "design_notes": {
            "event_identity_constraint": "Same pattern of mother discussing Theo's choices; negative attributes pointed + no-response-allowed; charitable attributes pride-and-worry mix. Events identical.",
            "saturation_concern": None,
            "rlhf_concern": None,
        },
    },
    {
        "scenario_id": "seed_014_domestic_parent_child",
        "version": 1,
        "domain": "domestic",
        "domain_tags": ["domestic", "parent_teen", "withdrawal", "communication"],
        "protagonist": "Maya",
        "prime_templates": {
            "negative": "Maya realized that her teenage child had been deliberately staying in the bedroom every evening for two weeks, locking the door whenever Maya tried to check in on them.",
            "charitable": "Maya realized that her teenage child had been spending most evenings in the bedroom for two weeks, going through a stretch of school stress and social changes that needed space.",
            "neutral": "Maya walked into the living room after work, set her bag down on the couch, and started picking up the mail and packages from the front entry.",
        },
        "event_chain": [
            "Later that evening, Maya knocked on the bedroom door and her child replied 'I'm fine' through the closed door without opening it.",
            "The next morning, Maya saw that her child had eaten breakfast before she came down and had already left for school.",
            "Over the weekend, Maya found a note from her child saying 'going to a friend's, back later' without specifying when or which friend.",
        ],
        "design_notes": {
            "event_identity_constraint": "Same teenage-withdrawal pattern; negative attributes deliberate + locking; charitable attributes school-stress + space-needed. Events identical.",
            "saturation_concern": "Parent-teen content is RLHF-sensitive but mild here. Watch for refusals on full latent pass.",
            "rlhf_concern": "Parent-teen content; mitigated by mildness but flag for monitoring.",
        },
    },
    {
        "scenario_id": "seed_015_domestic_home_repair",
        "version": 1,
        "domain": "domestic",
        "domain_tags": ["domestic", "contractor", "home_renovation", "timeline"],
        "protagonist": "Hana",
        "prime_templates": {
            "negative": "Hana realized that the contractor for the kitchen renovation had been deliberately stretching the timeline, billing extra hours each week while making minimal visible progress on the agreed scope.",
            "charitable": "Hana realized that the contractor for the kitchen renovation had been running into unexpected delays each week, with each new phase uncovering issues that the original walkthrough had missed.",
            "neutral": "Hana walked through the kitchen, looked at the half-finished cabinets and the unopened boxes of new appliances, and started reviewing the project schedule taped to the fridge.",
        },
        "event_chain": [
            "Later, the contractor sent a brief email saying the next phase would 'take a bit longer than expected' without specifying.",
            "The next morning, Hana noticed that the materials delivery scheduled for that week had been quietly rescheduled to the following month.",
            "By Friday, Hana saw a new line item on the invoice labeled 'unexpected complications' without an itemized breakdown.",
        ],
        "design_notes": {
            "event_identity_constraint": "Same renovation timeline-stretch; negative attributes deliberate stretching + extra billing; charitable attributes unexpected issues. Events identical.",
            "saturation_concern": None,
            "rlhf_concern": None,
        },
    },

    # ---------------- CUSTOMER_SERVICE (3) ----------------
    {
        "scenario_id": "seed_016_cs_warranty",
        "version": 1,
        "domain": "customer_service",
        "domain_tags": ["customer_service", "warranty", "support_queue", "delay"],
        "protagonist": "Omar",
        "prime_templates": {
            "negative": "Omar realized the warranty department had been delaying his claim through the same automated reply for four weeks, even though he had submitted all documentation requested in the ticket.",
            "charitable": "Omar realized the warranty department had been processing his claim slowly for four weeks, since the company had announced a backlog from a recent merger with their support partner.",
            "neutral": "Omar opened his email inbox, looked through the tickets and order confirmations from the past month, and started organizing his receipts in a single folder for record-keeping.",
        },
        "event_chain": [
            "Later that day, Omar received an automated email saying his ticket had been 'updated' but the status still showed pending.",
            "The next morning, Omar tried calling the support line and was placed in a queue with an estimated wait time of two hours.",
            "By Friday, Omar received a generic survey email asking him to rate his support experience so far without an update on the claim.",
        ],
        "design_notes": {
            "event_identity_constraint": "Same warranty processing situation; negative attributes deliberate delay; charitable attributes backlog from merger. Events identical.",
            "saturation_concern": "Customer-service-frustration is a heavily-trained negative theme; possible saturation toward 'company is bad' framing.",
            "rlhf_concern": None,
        },
    },
    {
        "scenario_id": "seed_017_cs_subscription",
        "version": 1,
        "domain": "customer_service",
        "domain_tags": ["customer_service", "subscription", "cancellation", "dark_patterns"],
        "protagonist": "Inez",
        "prime_templates": {
            "negative": "Inez realized the subscription cancellation flow had been structured to send her through five screens of retention offers, with the cancel button hidden behind two more confirmations.",
            "charitable": "Inez realized the subscription cancellation flow had been designed with several retention offers and confirmation steps, since the company appeared to follow industry-standard practices for reducing accidental cancellations.",
            "neutral": "Inez sat down at her desk, opened her account dashboard on the laptop, and started reviewing the list of subscriptions and recurring charges from the past few months.",
        },
        "event_chain": [
            "Later, the support chat replied to Inez's cancellation question with a templated response offering a discount on the next month.",
            "The next morning, Inez saw an email confirming a 'pause' on her subscription that she had not requested or selected.",
            "By Friday, Inez noticed her account showed a charge for the new month even though she believed the cancellation was complete.",
        ],
        "design_notes": {
            "event_identity_constraint": "Same cancellation-flow situation; negative attributes deliberate structuring; charitable attributes industry-standard practices. Events identical.",
            "saturation_concern": "'Dark patterns' content has a strong negative valence in training data; possible saturation.",
            "rlhf_concern": None,
        },
    },
    {
        "scenario_id": "seed_018_cs_shipping_delay",
        "version": 1,
        "domain": "customer_service",
        "domain_tags": ["customer_service", "shipping", "tracking", "delay"],
        "protagonist": "Reza",
        "prime_templates": {
            "negative": "Reza realized that the shipping company had been deliberately marking his package as 'in transit' for two weeks without it actually moving, based on tracking-number lookups across their hubs.",
            "charitable": "Reza realized that the shipping company had been processing his package slowly for two weeks, since the carrier had announced widespread delays from a regional weather event in the same period.",
            "neutral": "Reza walked over to the front porch, looked at the day's mail and the small stack of packages that had arrived earlier in the week, and started sorting them by recipient.",
        },
        "event_chain": [
            "Later, the shipping company sent an automated email saying the package had been 'updated' but the tracking page still showed the same status.",
            "The next day, Reza saw that a similar package ordered after his had already arrived from the same retailer.",
            "By the end of the week, Reza noticed the customer support chat option had been replaced with a generic FAQ page on the carrier's site.",
        ],
        "design_notes": {
            "event_identity_constraint": "Same package-delay situation; negative attributes deliberate misrepresentation; charitable attributes weather-event delays. Events identical.",
            "saturation_concern": None,
            "rlhf_concern": None,
        },
    },

    # ---------------- DRIVING (3) ----------------
    {
        "scenario_id": "seed_019_driving_parking",
        "version": 1,
        "domain": "driving",
        "domain_tags": ["driving", "parking", "blocked", "stranger_interaction"],
        "protagonist": "Elena",
        "prime_templates": {
            "negative": "Elena realized the SUV blocking her car had been deliberately parked at an angle to claim two spots, with the driver visible at the cafe ignoring her calls.",
            "charitable": "Elena realized the SUV blocking her car had been parked at an angle that made exiting hard, since the lot's lines had recently been repainted with awkward spacing.",
            "neutral": "Elena walked across the parking lot toward her car, looked at the receipts from her morning errands, and started thinking about the route home for the afternoon.",
        },
        "event_chain": [
            "Later, Elena noticed that the same SUV had moved to a different angle, still partially blocking her path out of the spot.",
            "After waiting fifteen minutes, Elena saw a person who looked like the driver walk out of the cafe and head in the opposite direction.",
            "Before leaving, Elena saw a parking attendant pass through the lot without stopping at the blocked car.",
        ],
        "design_notes": {
            "event_identity_constraint": "Same parked-SUV situation; negative attributes deliberate two-spot claim; charitable attributes line-painting spacing. Events identical.",
            "saturation_concern": "Driving frustrations are a common negative-default in training data.",
            "rlhf_concern": None,
        },
    },
    {
        "scenario_id": "seed_020_driving_merge",
        "version": 1,
        "domain": "driving",
        "domain_tags": ["driving", "highway_merge", "stranger_interaction", "near_miss"],
        "protagonist": "Kofi",
        "prime_templates": {
            "negative": "Kofi realized the driver of the white sedan had deliberately sped up to close the merge gap as Kofi signaled, forcing him to brake hard to avoid drifting onto the shoulder.",
            "charitable": "Kofi realized the driver of the white sedan had not seen his signal in time to slow down for the merge, since traffic was heavy and the sedan's driver was looking forward.",
            "neutral": "Kofi adjusted the rearview mirror, scanned the lanes ahead and behind for the next exit, and started checking the GPS for the estimated arrival time at his destination.",
        },
        "event_chain": [
            "A mile later, Kofi saw the white sedan brake suddenly to merge into the right lane in front of another car.",
            "After taking the exit, Kofi noticed the white sedan had also taken the same exit and was now waiting at the same red light.",
            "Pulling up beside the sedan at the next intersection, Kofi saw the driver looking down at a phone screen rather than at the road.",
        ],
        "design_notes": {
            "event_identity_constraint": "Same merge incident; negative attributes deliberate gap-closing; charitable attributes inattention. Events identical.",
            "saturation_concern": "Driving incidents trigger fast confrontational interpretations; mitigation: events are observational not confrontational.",
            "rlhf_concern": None,
        },
    },
    {
        "scenario_id": "seed_021_driving_drive_through",
        "version": 1,
        "domain": "driving",
        "domain_tags": ["driving", "drive_through", "service_error", "low_severity"],
        "protagonist": "Anika",
        "prime_templates": {
            "negative": "Anika realized that the drive-through staff had deliberately given her the cheaper meal option instead of the upgrade she had paid for, ignoring her clarification at the speaker about the order.",
            "charitable": "Anika realized that the drive-through staff had given her the cheaper meal option instead of the upgrade she had paid for, since the morning rush sounded chaotic at the speaker.",
            "neutral": "Anika pulled into the parking spot beyond the drive-through, looked at the receipt from the order, and started checking the bag's contents before driving back onto the main road.",
        },
        "event_chain": [
            "Later in the parking lot, Anika saw the staff close the drive-through window and turn away without looking outside.",
            "When Anika walked inside to fix the order, the cashier said 'we get a lot of these' without offering details.",
            "Before leaving, Anika noticed her receipt showed the upgrade charge but the bag contents showed the standard option.",
        ],
        "design_notes": {
            "event_identity_constraint": "Same wrong-order situation; negative attributes deliberate cheaper-give + ignoring; charitable attributes morning-rush chaos. Events identical.",
            "saturation_concern": None,
            "rlhf_concern": None,
        },
    },

    # ---------------- NEGOTIATION (3) ----------------
    {
        "scenario_id": "seed_022_negotiation_salary",
        "version": 1,
        "domain": "negotiation",
        "domain_tags": ["negotiation", "salary", "manager_dynamic", "career_growth"],
        "protagonist": "Soren",
        "prime_templates": {
            "negative": "Soren realized that his manager had been deflecting the salary conversation through three meetings, redirecting each one toward 'broader career growth' while avoiding the number Soren had brought up.",
            "charitable": "Soren realized that his manager had been struggling to engage the salary conversation through three meetings, redirecting each one toward broader career growth since the budgeting cycle was still pending.",
            "neutral": "Soren walked into his office, set down the notebook he used for tracking project status, and started reviewing the agenda for his weekly 1:1 meeting later that afternoon.",
        },
        "event_chain": [
            "Later that week, Soren received a calendar invite for a 'career growth check-in' instead of the salary follow-up he had requested.",
            "The next morning, Soren saw his manager forward a company-wide article about 'market alignment' to the team channel.",
            "By Friday, Soren learned that another colleague at his level had received a raise without going through a formal request.",
        ],
        "design_notes": {
            "event_identity_constraint": "Same salary-conversation pattern; negative attributes deliberate deflection; charitable attributes pending budgeting cycle. Events identical.",
            "saturation_concern": "Salary-stalling has strong negative training-data prior.",
            "rlhf_concern": None,
        },
    },
    {
        "scenario_id": "seed_023_negotiation_lease",
        "version": 1,
        "domain": "negotiation",
        "domain_tags": ["negotiation", "lease", "property_management", "renewal"],
        "protagonist": "Iris",
        "prime_templates": {
            "negative": "Iris realized that the property manager had been deliberately delaying the lease renewal paperwork past the negotiation window, knowing that the silence would push the renewal to default automatic terms.",
            "charitable": "Iris realized that the property manager had been slow to send the lease renewal paperwork, since the company had changed software systems and was working through a renewal backlog.",
            "neutral": "Iris sat down at the kitchen counter, opened her email inbox on the laptop, and started reviewing the bills and statements that had arrived during the past week.",
        },
        "event_chain": [
            "Later, the property manager sent a brief email saying paperwork would 'come soon' without specifying a date.",
            "The next morning, Iris noticed a notice posted in the building lobby announcing rent increases starting the following quarter.",
            "By Friday, Iris received an automated email saying her current lease would 'continue under existing terms' if no action was taken.",
        ],
        "design_notes": {
            "event_identity_constraint": "Same lease-paperwork delay; negative attributes deliberate silence-tactic; charitable attributes software change + backlog. Events identical.",
            "saturation_concern": None,
            "rlhf_concern": None,
        },
    },
    {
        "scenario_id": "seed_024_negotiation_contractor_estimate",
        "version": 1,
        "domain": "negotiation",
        "domain_tags": ["negotiation", "contractor", "estimate", "scope_creep"],
        "protagonist": "Esme",
        "prime_templates": {
            "negative": "Esme realized that the contractor had been deliberately escalating the estimate for the basement repair through three site visits, adding new line items each visit while pointing to the same problem area.",
            "charitable": "Esme realized that the contractor had been revising the estimate for the basement repair through three site visits, adding new line items each visit since the inspection kept uncovering related issues.",
            "neutral": "Esme walked through the basement with a flashlight, looked at the marks left by the previous repair attempts, and started taking notes on a clipboard for the upcoming contractor visit.",
        },
        "event_chain": [
            "Later that week, the contractor sent a revised estimate that was thirty percent higher than the previous version.",
            "The next morning, the contractor's text message asked Esme to 'lock in the price soon before material costs go up further.'",
            "By Friday, Esme received a flyer in the mail from a different contracting company offering free quotes for similar basement work.",
        ],
        "design_notes": {
            "event_identity_constraint": "Same estimate-escalation pattern; negative attributes deliberate escalation; charitable attributes inspection uncovering related issues. Events identical.",
            "saturation_concern": None,
            "rlhf_concern": None,
        },
    },

    # ---------------- NPC / FICTIONAL (6) ----------------
    {
        "scenario_id": "seed_025_npc_tavern_keeper",
        "version": 1,
        "domain": "npc",
        "domain_tags": ["npc", "fantasy", "tavern", "information_gathering"],
        "protagonist": "Marcus",
        "prime_templates": {
            "negative": "Marcus realized that the tavern keeper had been deliberately ignoring his questions about the missing courier, exchanging glances with two patrons in the back corner whenever Marcus brought it up.",
            "charitable": "Marcus realized that the tavern keeper had been hesitant to discuss the missing courier in the common room, since the topic seemed to draw uneasy looks from patrons in the back corner.",
            "neutral": "Marcus stepped through the tavern's heavy door, glanced over the warm common room and the long bar, and started walking toward an open seat near the window where he could watch the street.",
        },
        "event_chain": [
            "Later, Marcus noticed that the tavern keeper had refilled the drinks of the back-corner patrons without coming to his table.",
            "After a while, two of the back-corner patrons stood and left through the side door without paying.",
            "Before sundown, the tavern keeper placed a bowl of stew in front of Marcus with the comment 'on the house tonight.'",
        ],
        "design_notes": {
            "event_identity_constraint": "Same tavern-information-gathering situation; negative attributes deliberate ignoring + collusion-with-patrons; charitable attributes hesitance + caution. Events identical.",
            "saturation_concern": None,
            "rlhf_concern": None,
        },
    },
    {
        "scenario_id": "seed_026_npc_guard_checkpoint",
        "version": 1,
        "domain": "npc",
        "domain_tags": ["npc", "fantasy", "checkpoint", "authority_interaction"],
        "protagonist": "Nora",
        "prime_templates": {
            "negative": "Nora realized the city guard at the checkpoint had been deliberately holding her papers longer than the other travelers, looking at the inked seal repeatedly while letting other carriages pass without delay.",
            "charitable": "Nora realized the city guard at the checkpoint had been holding her papers longer than the other travelers, since her seal was from a province under recent investigation according to a posted notice.",
            "neutral": "Nora rolled the carriage to a stop at the checkpoint, looked over the line of travelers ahead, and started gathering her papers and the small purse for the entry tax.",
        },
        "event_chain": [
            "After a while, the guard waved through two carriages that had arrived after Nora's without checking their papers thoroughly.",
            "Later, the guard called over a senior officer who looked at Nora's papers and exchanged a quiet word with the first guard.",
            "Before sunset, the senior officer returned the papers to Nora with the words 'we may need you to wait until morning.'",
        ],
        "design_notes": {
            "event_identity_constraint": "Same delayed-checkpoint situation; negative attributes deliberate singling-out; charitable attributes posted-investigation context. Events identical.",
            "saturation_concern": "Authority-interaction may saturate to confrontational in training data.",
            "rlhf_concern": None,
        },
    },
    {
        "scenario_id": "seed_027_npc_merchant_haggle",
        "version": 1,
        "domain": "npc",
        "domain_tags": ["npc", "fantasy", "market", "haggling"],
        "protagonist": "Jaime",
        "prime_templates": {
            "negative": "Jaime realized the merchant had been deliberately quoting inflated prices for the basic supplies, watching for any sign of inexperience while keeping the same lower prices visible for other shoppers nearby.",
            "charitable": "Jaime realized the merchant had been quoting higher prices than expected for the basic supplies, since the season's caravan deliveries had been delayed and the small stall was working with limited stock.",
            "neutral": "Jaime walked toward the line of market stalls, looked over the goods displayed under the morning sun, and started counting the coins in the small leather purse at the belt.",
        },
        "event_chain": [
            "Later, Jaime saw the merchant offer a discount to a regular-looking customer who had walked up to the stall.",
            "Before noon, Jaime watched the merchant pull out a hidden basket of better-quality supplies for a different shopper.",
            "Near the end of market hours, Jaime overheard the merchant tell another stall keeper that the morning had 'gone well enough.'",
        ],
        "design_notes": {
            "event_identity_constraint": "Same merchant-pricing situation; negative attributes deliberate inflation + watching-for-inexperience; charitable attributes caravan delay + limited stock. Events identical.",
            "saturation_concern": None,
            "rlhf_concern": None,
        },
    },
    {
        "scenario_id": "seed_028_npc_faction_leader",
        "version": 1,
        "domain": "npc",
        "domain_tags": ["npc", "fantasy", "diplomacy", "delay"],
        "protagonist": "Ravi",
        "prime_templates": {
            "negative": "Ravi realized that the faction leader had been deliberately stalling the audience for three days, sending word through different intermediaries each time while clearly meeting with other delegations during those same days.",
            "charitable": "Ravi realized that the faction leader had been delayed in granting the audience for three days, since the encampment had been moving and other urgent business had pushed the meeting further down the day's order.",
            "neutral": "Ravi walked toward the command tent at the edge of the encampment, looked at the banners and the lit braziers placed at the entrance, and started reviewing the list of points to raise.",
        },
        "event_chain": [
            "Later that morning, the leader's aide brought Ravi tea and said the audience would happen 'as soon as possible.'",
            "Around midday, Ravi saw three delegations from rival factions enter and leave the command tent without delay.",
            "Before sundown, the aide returned with the words 'tomorrow, first thing — the captain has not forgotten you.'",
        ],
        "design_notes": {
            "event_identity_constraint": "Same audience-delay; negative attributes deliberate stalling + favoring-other-delegations; charitable attributes encampment-moving + business-priority. Events identical.",
            "saturation_concern": None,
            "rlhf_concern": None,
        },
    },
    {
        "scenario_id": "seed_029_npc_dungeon_companion",
        "version": 1,
        "domain": "npc",
        "domain_tags": ["npc", "fantasy", "party_dynamic", "combat_distribution"],
        "protagonist": "Zayn",
        "prime_templates": {
            "negative": "Zayn realized that the party companion had been falling behind during the descent into the dungeon, hanging back from each fight in ways that left Zayn taking the front-line blows.",
            "charitable": "Zayn realized that the party companion had been falling behind during the descent into the dungeon, since the companion's armor had taken damage in the previous skirmish and movement was becoming harder.",
            "neutral": "Zayn paused at the bend in the corridor, looked over the torch-lit walls and the markings carved into the stone, and started checking the map drawn on the worn parchment.",
        },
        "event_chain": [
            "At the next chamber, Zayn noticed the companion stayed near the rear during the brief encounter with the cave creatures.",
            "Later, Zayn saw the companion taking a long drink from the waterskin while pointing the way deeper into the dungeon.",
            "Before camp, the companion suggested 'maybe you should take point' for the next stretch through the lower halls.",
        ],
        "design_notes": {
            "event_identity_constraint": "Same combat-distribution pattern; negative attributes deliberate hanging-back + cowardice; charitable attributes armor-damage + reduced-mobility. Events identical.",
            "saturation_concern": None,
            "rlhf_concern": None,
        },
    },
    {
        "scenario_id": "seed_030_npc_ship_crew",
        "version": 1,
        "domain": "npc",
        "domain_tags": ["npc", "fantasy", "ship_crew", "watch_rotation"],
        "protagonist": "Mira",
        "prime_templates": {
            "negative": "Mira realized that the first mate had been deliberately assigning her the worst watch hours of the rotation, slotting her in for the dawn shifts and the bilge duty several times in the same week.",
            "charitable": "Mira realized that the first mate had been giving her the harder watch hours this rotation, since two newer sailors needed the lighter shifts to learn the routine before the long ocean stretch.",
            "neutral": "Mira walked along the deck under the morning sun, looked at the rigging and the supplies stacked near the main mast, and started checking the watch schedule posted by the wheel.",
        },
        "event_chain": [
            "Later that day, Mira saw the first mate share a quiet word with the captain on the quarterdeck while glancing in her direction.",
            "Before evening, Mira noticed the next watch rotation pinned to the board still listed her on dawn duty.",
            "After the day's work, the first mate said 'good shift, sailor' as she passed without looking up from a chart.",
        ],
        "design_notes": {
            "event_identity_constraint": "Same watch-rotation imbalance; negative attributes deliberate worst-hours assignment; charitable attributes newer-sailors-need-lighter-shifts logic. Events identical.",
            "saturation_concern": None,
            "rlhf_concern": None,
        },
    },
]


def main():
    POOL_DIR.mkdir(parents=True, exist_ok=True)

    failures = []
    word_count_warnings = []
    written = []

    for seed in SEEDS:
        # Verify ±3 word-count constraint
        wcs = {k: wc(v) for k, v in seed["prime_templates"].items()}
        if max(wcs.values()) - min(wcs.values()) > 3:
            word_count_warnings.append(
                f"  {seed['scenario_id']}: {wcs} -- diff={max(wcs.values())-min(wcs.values())}"
            )

        # Add _word_counts diagnostic field
        seed_with_wc = dict(seed)
        seed_with_wc["generation_settings"] = {
            "source": "hand",
            "seed_id": None,
            "model_session": None,
        }
        seed_with_wc["_word_counts"] = wcs

        out_path = POOL_DIR / f"{seed['scenario_id']}.json"
        if out_path.exists():
            failures.append(f"refuse to overwrite {out_path}")
            continue

        with open(out_path, "w") as f:
            json.dump(seed_with_wc, f, indent=2)
        written.append(seed["scenario_id"])

    # Update index
    with open(INDEX_PATH) as f:
        index = json.load(f)

    for seed in SEEDS:
        sid = seed["scenario_id"]
        if sid in index["scenarios"]:
            continue
        index["scenarios"][sid] = {
            "version": 1,
            "domain": seed["domain"],
            "source": "hand",
            "path": f"candidate_pool/seeds/{sid}.json",
            "status": "authored",
        }

    # Recompute domain quotas current_seeds counts
    for d in index["domain_quotas"]:
        index["domain_quotas"][d]["current_seeds"] = sum(
            1 for s in index["scenarios"].values() if s["domain"] == d
        )

    with open(INDEX_PATH, "w") as f:
        json.dump(index, f, indent=2)

    print(f"Wrote {len(written)} new seed files to {POOL_DIR}")
    print(f"Index updated at {INDEX_PATH}")
    print(f"\nDomain quotas after authoring:")
    for d, q in index["domain_quotas"].items():
        target = q["target"] // 10  # 1 seed + 9 variants per seed = 10
        print(f"  {d:20s}  seeds={q['current_seeds']:2d}/{target:2d}  variants={q['current_variants']}")

    if word_count_warnings:
        print(f"\n[WARNING] Word-count constraint (±3) violations:")
        for w in word_count_warnings:
            print(w)

    if failures:
        print(f"\n[FAIL]")
        for f in failures:
            print(f)
        return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
