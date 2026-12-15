"""Generate a reproducible synthetic dataset of 600 diverse academic notices."""

import random
from typing import Callable

import pandas as pd

from src.config import FILE_ENCODING, RANDOM_SEED, RAW_DATASET_PATH
from src.utils import ensure_directory

# Diverse domain vocabularies for realistic academic notices
COMPANIES = [
    "Amazon",
    "Infosys",
    "TCS",
    "Wipro",
    "Accenture",
    "Cognizant",
    "Capgemini",
    "Bosch Global Software",
    "Deloitte",
    "IBM",
    "Cisco",
    "Oracle",
    "Samsung R&D",
    "SAP Labs",
    "Qualcomm",
    "Texas Instruments",
    "Mercedes-Benz R&D",
    "Mindtree",
    "Tech Mahindra",
    "Honeywell",
]

ROLES = [
    "Software Development Engineer",
    "Associate Software Engineer",
    "Systems Engineer",
    "Data Analyst",
    "Cloud Support Engineer",
    "Embedded Systems Trainee",
    "Cybersecurity Analyst",
    "Graduate Engineer Trainee",
    "Full Stack Developer Intern",
    "Machine Learning Intern",
]

PACKAGES = ["4.5 LPA", "6.5 LPA", "8.0 LPA", "10.5 LPA", "12.0 LPA", "15.0 LPA", "Rs. 35,000 per month"]

BRANCH_GROUPS = [
    "CSE, ISE and ECE",
    "CSE, ISE, AIML and AIDS",
    "CSE and ISE",
    "ECE, EEE and ETE",
    "CSE, ECE, EEE and ME",
    "all B.E. engineering",
    "CSE, ISE, ECE and AIML",
    "ME, CV and IEM",
]

CGPAS = ["6.5", "7.0", "7.5", "8.0", "8.5"]
PERCENTAGES = ["60%", "65%", "70%", "75%"]
BATCHES = ["2026", "2027", "2028"]
SEMESTERS = ["5th", "6th", "7th", "8th"]

SUBJECTS = [
    "Natural Language Processing",
    "Computer Networks",
    "Operating Systems",
    "Database Management Systems",
    "Machine Learning",
    "Compiler Design",
    "Cloud Computing",
    "Software Engineering",
    "Computer Organization and Architecture",
    "Design and Analysis of Algorithms",
    "Cryptography and Network Security",
    "Big Data Analytics",
]

SUBJECT_CODES = [
    "S7CCSI03",
    "21CS71",
    "21CS72",
    "21CS63",
    "21IS74",
    "21EC62",
    "21AI73",
    "21CS54",
]

WORKSHOP_TOPICS = [
    "Cloud Computing and Kubernetes",
    "Generative AI and Prompt Engineering",
    "Full-Stack Web Development with React",
    "IoT and Embedded Edge Systems",
    "Cybersecurity and Ethical Hacking",
    "Data Visualization and Power BI",
    "Natural Language Processing with spaCy",
    "Competitive Programming and System Design",
    "Docker and DevOps Automation",
    "VLSI Design Verification",
    "Blockchain Smart Contracts",
    "Technical Interview Readiness",
]

SPEAKERS = [
    "Dr. Rajesh Kulkarni",
    "Mr. Vikramaditya Rao",
    "Ms. Ananya Deshmukh",
    "Prof. Karthik Hegde",
    "Mr. Arjun Menon",
    "Dr. Meera Subramanian",
    "Ms. Sneha Joshi",
    "Mr. Pradeep Nair",
]

SCHOLARSHIPS = [
    "SSP Post-Matric Scholarship",
    "AICTE Pragati Scholarship",
    "NSP Central Sector Merit Scholarship",
    "Vidyasiri Fee Concession Scheme",
    "SIT Alumni Merit-cum-Means Scholarship",
    "Karnataka e-Pass Minority Scholarship",
    "Foundation for Excellence (FFE) Scholarship",
    "ONGC Engineering Merit Scholarship",
    "HDFC Badhte Kadam Scholarship",
    "Reliance Foundation Undergraduate Scholarship",
]

LOCATIONS = [
    "Seminar Hall 1",
    "Seminar Hall 2",
    "Main Auditorium",
    "CSE Computer Lab 3",
    "Placement Cell",
    "Room No. 204",
    "Room No. 312",
    "Central Library",
    "Dr. Shivakumara Swamiji Auditorium",
    "Academic Block Conference Hall",
    "ISE Lab 2",
    "Examination Section",
]

DEPARTMENTS = [
    "Computer Science and Engineering",
    "Information Science and Engineering",
    "Electronics and Communication Engineering",
    "Electrical and Electronics Engineering",
    "Artificial Intelligence and Machine Learning",
    "Mechanical Engineering",
    "Civil Engineering",
]

DATES_LONG = [
    "14 December 2026",
    "18 December 2026",
    "21 December 2026",
    "24 December 2026",
    "28 December 2026",
    "04 January 2027",
    "08 January 2027",
    "12 January 2027",
    "19 January 2027",
    "25 January 2027",
    "02 February 2027",
    "10 February 2027",
]

DATES_ALT = [
    "December 16, 2026",
    "December 22, 2026",
    "January 06, 2027",
    "January 15, 2027",
    "18/12/2026",
    "23/12/2026",
    "05-01-2027",
    "14-01-2027",
    "2026-12-20",
    "2027-01-22",
    "2027-02-05",
]

EVENT_DATES = [
    "29 December 2026",
    "30 December 2026",
    "09 January 2027",
    "16 January 2027",
    "20 January 2027",
    "27 January 2027",
    "03 February 2027",
    "14 February 2027",
]

TIMES = ["9:30 AM", "10 AM", "10:30 AM", "11:00 AM", "2:00 PM", "4:30 PM", "5 PM", "05:00 PM", "17:00"]

LINKS = [
    "https://forms.gle/sitNoticeReg2026",
    "https://portal.sit.ac.in/register",
    "https://forms.example.com/campus-apply",
    "https://placements.sit.ac.in/apply",
    "https://scholarships.karnataka.gov.in/portal",
    "https://events.sit.ac.in/signup",
    "https://lms.sit.ac.in/submissions",
]

EMAILS = [
    "placement@sit.ac.in",
    "examcell@sit.ac.in",
    "scholarship@sit.ac.in",
    "csehod@sit.ac.in",
    "workshops@sit.ac.in",
    "dean.academics@sit.ac.in",
]

DOCS_PHRASES = [
    "updated resume and college ID card",
    "two passport-size photographs and marksheets",
    "college ID card, Aadhaar card and printed application form",
    "semester grade cards and bonafide certificate",
    "updated CV and photocopy of 10th and 12th marksheets",
]


def _build_placement_templates() -> list[Callable[[random.Random], str]]:
    return [
        lambda r: (
            f"{r.choice(COMPANIES)} will conduct a campus placement drive for {r.choice(ROLES)} "
            f"on {r.choice(EVENT_DATES)} at {r.choice(TIMES)} in {r.choice(LOCATIONS)}. "
            f"Students of the {r.choice(BATCHES)} batch from {r.choice(BRANCH_GROUPS)} branches "
            f"with a minimum CGPA of {r.choice(CGPAS)} and no active backlogs must register before "
            f"{r.choice(DATES_LONG)} at {r.choice(TIMES)} via {r.choice(LINKS)}."
        ),
        lambda r: (
            f"Notice from Training and Placement Cell: Pre-placement talk and online aptitude test by "
            f"{r.choice(COMPANIES)} ({r.choice(PACKAGES)}) is scheduled on {r.choice(EVENT_DATES)}. "
            f"Eligible {r.choice(BATCHES)} graduates with {r.choice(CGPAS)} CGPA and above must upload "
            f"their resume and confirm participation before {r.choice(DATES_ALT)}."
        ),
        lambda r: (
            f"Pool campus recruitment alert: {r.choice(COMPANIES)} is hiring {r.choice(ROLES)} trainees. "
            f"Eligibility criteria require {r.choice(BRANCH_GROUPS)} students with at least {r.choice(PERCENTAGES)} "
            f"throughout academics and maximum one active backlog. Registration closes on {r.choice(DATES_LONG)}."
        ),
        lambda r: (
            f"All shortlisted candidates for the {r.choice(COMPANIES)} technical interview round must report "
            f"at the {r.choice(LOCATIONS)} on {r.choice(EVENT_DATES)} at {r.choice(TIMES)}. "
            f"Bring your {r.choice(DOCS_PHRASES)}. Do not carry mobile phones inside the interview panel room."
        ),
        lambda r: (
            f"Internship-to-PPO opportunity at {r.choice(COMPANIES)}: {r.choice(SEMESTERS)} semester students "
            f"of the {r.choice(BATCHES)} passing out batch having CGPA >= {r.choice(CGPAS)} may apply before "
            f"{r.choice(DATES_ALT)}. Send queries to {r.choice(EMAILS)}."
        ),
        lambda r: (
            f"Campus hiring update for {r.choice(BATCHES)} batch: {r.choice(COMPANIES)} has opened applications "
            f"for {r.choice(ROLES)}. Interested students from {r.choice(BRANCH_GROUPS)} should fill the registration "
            f"form at {r.choice(LINKS)} no later than {r.choice(DATES_LONG)} at {r.choice(TIMES)}."
        ),
        lambda r: (
            f"Placement drive schedule announcement: {r.choice(COMPANIES)} will hold group discussions and "
            f"HR rounds in {r.choice(LOCATIONS)} on {r.choice(EVENT_DATES)}. Candidates must carry their "
            f"college ID card and printed resume. Formal dress code is mandatory."
        ),
        lambda r: (
            f"Students of {r.choice(BRANCH_GROUPS)} graduating in {r.choice(BATCHES)} with minimum {r.choice(CGPAS)} CGPA "
            f"and zero standing arrears are invited to apply for the {r.choice(COMPANIES)} recruitment test. "
            f"Last date to apply is {r.choice(DATES_LONG)}."
        ),
        lambda r: (
            f"Mock placement assessment conducted by the Placement Cell for {r.choice(BATCHES)} batch candidates "
            f"aspiring for {r.choice(COMPANIES)} will take place on {r.choice(EVENT_DATES)} at {r.choice(TIMES)}. "
            f"Register by {r.choice(DATES_ALT)} and bring your college ID card."
        ),
        lambda r: (
            f"Document verification for students selected in {r.choice(COMPANIES)} campus placement will be held "
            f"in {r.choice(LOCATIONS)} on {r.choice(EVENT_DATES)}. Bring original marksheets, Aadhaar card and "
            f"two passport-size photographs without fail."
        ),
        lambda r: (
            f"Urgent career services circular: {r.choice(COMPANIES)} coding challenge link has been shared with "
            f"eligible {r.choice(BATCHES)} batch registrants. Complete your profile verification before {r.choice(DATES_LONG)} "
            f"at {r.choice(TIMES)} or contact {r.choice(EMAILS)}."
        ),
        lambda r: (
            f"Off-campus referral drive through Placement Office: {r.choice(COMPANIES)} seeks {r.choice(ROLES)} "
            f"applicants from B.E. {r.choice(BRANCH_GROUPS)} streams with minimum {r.choice(PERCENTAGES)} marks. "
            f"Applications close on {r.choice(DATES_ALT)}."
        ),
        lambda r: (
            f"Students who registered for {r.choice(COMPANIES)} recruitment must attend the mandatory briefing "
            f"on {r.choice(EVENT_DATES)} at {r.choice(TIMES)} in {r.choice(LOCATIONS)}. "
            f"Carry a pen and your college ID card; laptops are not allowed."
        ),
        lambda r: (
            f"Summer internship placement call from {r.choice(COMPANIES)} offering stipend {r.choice(PACKAGES)}: "
            f"open to {r.choice(SEMESTERS)} semester {r.choice(BRANCH_GROUPS)} candidates with CGPA >= {r.choice(CGPAS)} "
            f"and no active backlogs. Submit resume via {r.choice(LINKS)} before {r.choice(DATES_LONG)}."
        ),
        lambda r: (
            f"Rescheduled campus drive notice: The {r.choice(COMPANIES)} selection process earlier planned for "
            f"this week will now be conducted on {r.choice(EVENT_DATES)} at {r.choice(LOCATIONS)}. "
            f"Fresh registrations remain open until {r.choice(DATES_ALT)}."
        ),
        lambda r: (
            f"Final call for {r.choice(BATCHES)} batch placement registration: {r.choice(COMPANIES)} portal closes "
            f"on {r.choice(DATES_LONG)} at {r.choice(TIMES)}. Only candidates with CGPA {r.choice(CGPAS)} and above "
            f"should submit their details at {r.choice(LINKS)}."
        ),
        lambda r: (
            f"Congratulations to students shortlisted by {r.choice(COMPANIES)}. Next round of technical interviews "
            f"takes place on {r.choice(EVENT_DATES)} in {r.choice(LOCATIONS)}. Confirm availability by emailing "
            f"{r.choice(EMAILS)} before {r.choice(DATES_ALT)}."
        ),
        lambda r: (
            f"Placement eligibility verification: {r.choice(COMPANIES)} requires minimum {r.choice(CGPAS)} CGPA, "
            f"at least {r.choice(PERCENTAGES)} in 12th standard and no active backlogs for {r.choice(BATCHES)} "
            f"passing out batch. Apply on {r.choice(LINKS)} by {r.choice(DATES_LONG)}."
        ),
        lambda r: (
            f"Pre-placement resume review clinic for {r.choice(BATCHES)} batch {r.choice(BRANCH_GROUPS)} students "
            f"targeting {r.choice(COMPANIES)} is arranged in {r.choice(LOCATIONS)} on {r.choice(EVENT_DATES)}. "
            f"Students must carry two printed copies of their updated CV."
        ),
        lambda r: (
            f"TPO Circular: {r.choice(COMPANIES)} will recruit {r.choice(ROLES)} candidates with package {r.choice(PACKAGES)}. "
            f"Register on the placement portal {r.choice(LINKS)} before {r.choice(DATES_LONG)} and submit your "
            f"academic transcripts during verification."
        ),
    ]


def _build_examination_templates() -> list[Callable[[random.Random], str]]:
    return [
        lambda r: (
            f"The end semester examination for {r.choice(SUBJECTS)} ({r.choice(SUBJECT_CODES)}) will be "
            f"conducted on {r.choice(EVENT_DATES)} at {r.choice(TIMES)} in {r.choice(LOCATIONS)}. "
            f"Students must bring their college ID card and hall ticket."
        ),
        lambda r: (
            f"Examination Cell Notification: Continuous Internal Evaluation (CIE-2) for {r.choice(SEMESTERS)} "
            f"semester {r.choice(SUBJECTS)} is scheduled on {r.choice(EVENT_DATES)} from {r.choice(TIMES)}. "
            f"Do not bring programmable calculators or smartwatches to the exam hall."
        ),
        lambda r: (
            f"Last date to pay the semester examination fee without fine for {r.choice(SEMESTERS)} semester "
            f"students is {r.choice(DATES_LONG)} at {r.choice(TIMES)}. Pay online through {r.choice(LINKS)} "
            f"and download the fee receipt."
        ),
        lambda r: (
            f"Practical and viva-voce examination for {r.choice(SUBJECTS)} will be held in {r.choice(LOCATIONS)} "
            f"on {r.choice(EVENT_DATES)} at {r.choice(TIMES)}. Candidates must carry duly signed lab records "
            f"and college identity cards."
        ),
        lambda r: (
            f"Supplementary / backlog examination registration is open for {r.choice(SUBJECTS)} ({r.choice(SUBJECT_CODES)}). "
            f"Eligible candidates must submit the exam application form and pay fees before {r.choice(DATES_ALT)} "
            f"at the {r.choice(LOCATIONS)}."
        ),
        lambda r: (
            f"Revaluation and photocopy of answer scripts for {r.choice(SEMESTERS)} semester SEE results: "
            f"apply via {r.choice(LINKS)} no later than {r.choice(DATES_LONG)}. Direct queries to {r.choice(EMAILS)}."
        ),
        lambda r: (
            f"Revised timetable alert: The {r.choice(SUBJECTS)} theory test originally planned earlier has been "
            f"rescheduled to {r.choice(EVENT_DATES)} at {r.choice(TIMES)}. Room allotment will be displayed at "
            f"{r.choice(LOCATIONS)}."
        ),
        lambda r: (
            f"Hall ticket distribution for {r.choice(SEMESTERS)} semester B.E. examinations begins on {r.choice(DATES_LONG)} "
            f"in the Department of {r.choice(DEPARTMENTS)}. Students must clear library dues and verify attendance "
            f"before collecting admit cards."
        ),
        lambda r: (
            f"Internal assessment makeup test for {r.choice(SUBJECTS)} is scheduled on {r.choice(EVENT_DATES)} "
            f"at {r.choice(TIMES)} in {r.choice(LOCATIONS)}. Only students with prior medical permission from "
            f"the HOD may appear."
        ),
        lambda r: (
            f"Seating arrangement for {r.choice(SUBJECT_CODES)} ({r.choice(SUBJECTS)}) examination on "
            f"{r.choice(EVENT_DATES)}: students must report 20 minutes early at {r.choice(LOCATIONS)}. "
            f"Mobile phones and Bluetooth devices are strictly prohibited inside the examination room."
        ),
        lambda r: (
            f"Project Phase-1 oral examination for {r.choice(SEMESTERS)} semester {r.choice(DEPARTMENTS)} students "
            f"will be conducted on {r.choice(EVENT_DATES)} starting at {r.choice(TIMES)} in {r.choice(LOCATIONS)}. "
            f"Bring three bound copies of your synopsis."
        ),
        lambda r: (
            f"Exam section circular: Students applying for grade improvement in {r.choice(SUBJECTS)} must register "
            f"on {r.choice(LINKS)} before {r.choice(DATES_ALT)} and submit the signed application form."
        ),
        lambda r: (
            f"Fast-track semester exam registration for {r.choice(SUBJECTS)} closes on {r.choice(DATES_LONG)} "
            f"at {r.choice(TIMES)}. Contact {r.choice(EMAILS)} if your course code {r.choice(SUBJECT_CODES)} is missing."
        ),
        lambda r: (
            f"Open-book internal quiz in {r.choice(SUBJECTS)} will take place on {r.choice(EVENT_DATES)} "
            f"at {r.choice(TIMES)} in {r.choice(LOCATIONS)}. Students may bring handwritten notes only; "
            f"electronic gadgets are not allowed."
        ),
        lambda r: (
            f"Verification of CIE marks and attendance shortage list for {r.choice(SEMESTERS)} semester is open "
            f"till {r.choice(DATES_LONG)}. Students must verify their marks on the academic portal and report "
            f"discrepancies to {r.choice(EMAILS)}."
        ),
        lambda r: (
            f"End semester lab exam batch allocation for {r.choice(SUBJECTS)} ({r.choice(SUBJECT_CODES)}): "
            f"Batch A reports on {r.choice(EVENT_DATES)} at {r.choice(TIMES)} in {r.choice(LOCATIONS)}. "
            f"Carry your college ID card and observation book."
        ),
        lambda r: (
            f"Controller of Examinations informs that {r.choice(SEMESTERS)} semester practical exams commence on "
            f"{r.choice(EVENT_DATES)}. Students without 85% attendance in {r.choice(SUBJECTS)} are not eligible "
            f"to appear."
        ),
        lambda r: (
            f"Last date to submit condonation forms for attendance shortfall before the {r.choice(SUBJECTS)} exam "
            f"is {r.choice(DATES_ALT)}. Submit supporting medical certificates to the Examination Section."
        ),
        lambda r: (
            f"Mid-term examination for {r.choice(SUBJECTS)} will be held on {r.choice(EVENT_DATES)} at {r.choice(TIMES)}. "
            f"Question paper covers Modules 1 to 3; carry your own scientific calculator."
        ),
        lambda r: (
            f"Download your updated {r.choice(SEMESTERS)} semester examination hall ticket from {r.choice(LINKS)} "
            f"before {r.choice(DATES_LONG)}. Report any spelling errors in your name immediately to {r.choice(EMAILS)}."
        ),
    ]


def _build_assignment_templates() -> list[Callable[[random.Random], str]]:
    return [
        lambda r: (
            f"Submit the {r.choice(SUBJECTS)} assignment on Module 3 before {r.choice(DATES_LONG)} "
            f"at {r.choice(TIMES)} on the LMS portal {r.choice(LINKS)}."
        ),
        lambda r: (
            f"Attention {r.choice(SEMESTERS)} semester students: Upload your {r.choice(SUBJECTS)} "
            f"({r.choice(SUBJECT_CODES)}) lab assignment report in PDF format by {r.choice(DATES_ALT)}. "
            f"Late submissions will not be evaluated."
        ),
        lambda r: (
            f"Department of {r.choice(DEPARTMENTS)} instructs all students taking {r.choice(SUBJECTS)} to "
            f"complete Problem Set 2 and submit handwritten solutions in {r.choice(LOCATIONS)} on or before "
            f"{r.choice(DATES_LONG)} at {r.choice(TIMES)}."
        ),
        lambda r: (
            f"Mini-project Phase 1 deliverable for {r.choice(SUBJECTS)}: teams must upload source code, "
            f"dataset documentation and a brief report via {r.choice(LINKS)} no later than {r.choice(DATES_LONG)}."
        ),
        lambda r: (
            f"Reminder for {r.choice(SUBJECT_CODES)} {r.choice(SUBJECTS)} coursework: submit Assignment-1 "
            f"before {r.choice(DATES_ALT)} at {r.choice(TIMES)} and email your team member list to {r.choice(EMAILS)}."
        ),
        lambda r: (
            f"All {r.choice(SEMESTERS)} semester learners enrolled in {r.choice(SUBJECTS)} are required to "
            f"complete the online coding assignment before {r.choice(DATES_LONG)}. Plagiarized code will receive zero marks."
        ),
        lambda r: (
            f"Deadline extension notice: The submission deadline for the {r.choice(SUBJECTS)} case study "
            f"assignment has been moved to {r.choice(DATES_LONG)} at {r.choice(TIMES)}. Upload only a single PDF file."
        ),
        lambda r: (
            f"Students must submit their {r.choice(SUBJECTS)} seminar report and PowerPoint slides before "
            f"{r.choice(DATES_ALT)} via {r.choice(LINKS)}. Bring a hard copy during the review in {r.choice(LOCATIONS)}."
        ),
        lambda r: (
            f"Weekly lab exercise submission for {r.choice(SUBJECTS)}: commit your Jupyter notebook and "
            f"output screenshots before {r.choice(DATES_LONG)} at {r.choice(TIMES)}. Do not upload zip archives exceeding 10 MB."
        ),
        lambda r: (
            f"Course instructor {r.choice(SPEAKERS)} has posted Assignment 4 for {r.choice(SUBJECTS)} ({r.choice(SUBJECT_CODES)}). "
            f"Solve all five numerical questions and submit them in {r.choice(LOCATIONS)} by {r.choice(DATES_LONG)}."
        ),
        lambda r: (
            f"Peer-review task for {r.choice(SUBJECTS)} assignment: verify your assigned teammate's submission "
            f"on {r.choice(LINKS)} and upload your evaluation rubric before {r.choice(DATES_ALT)}."
        ),
        lambda r: (
            f"Final year project documentation submission: upload the signed abstract and literature survey "
            f"for {r.choice(DEPARTMENTS)} before {r.choice(DATES_LONG)} at {r.choice(TIMES)}."
        ),
        lambda r: (
            f"Mandatory Continuous Assessment Task for {r.choice(SUBJECTS)}: complete the 10-page technical survey "
            f"and submit it before {r.choice(DATES_LONG)}. Queries may be sent to {r.choice(EMAILS)}."
        ),
        lambda r: (
            f"Attention students of {r.choice(SUBJECT_CODES)}: Experiment 5 and 6 observation records must be "
            f"submitted for signature in {r.choice(LOCATIONS)} by {r.choice(DATES_ALT)} at {r.choice(TIMES)}."
        ),
        lambda r: (
            f"Term paper submission guidelines for {r.choice(SUBJECTS)}: upload your IEEE-formatted report to "
            f"{r.choice(LINKS)} before {r.choice(DATES_LONG)}. Ensure similarity index is below 15 percent."
        ),
        lambda r: (
            f"Data cleaning and SQL query assignment for {r.choice(SUBJECTS)} is due on {r.choice(DATES_LONG)} "
            f"at {r.choice(TIMES)}. Upload your `.sql` script and output PDF on the course portal."
        ),
        lambda r: (
            f"Students who missed the first {r.choice(SUBJECTS)} homework deadline may submit a supplementary "
            f"assignment to {r.choice(SPEAKERS)} in {r.choice(LOCATIONS)} no later than {r.choice(DATES_ALT)}."
        ),
        lambda r: (
            f"Practical record completion check for {r.choice(SEMESTERS)} semester {r.choice(SUBJECTS)}: "
            f"bring your bound lab manual and submit Assignment 3 before {r.choice(DATES_LONG)}."
        ),
        lambda r: (
            f"Algorithm implementation assignment in {r.choice(SUBJECTS)} ({r.choice(SUBJECT_CODES)}): "
            f"upload well-commented Python source code and time complexity analysis before {r.choice(DATES_LONG)} "
            f"at {r.choice(TIMES)}."
        ),
        lambda r: (
            f"Group assignment submission notice: one representative per batch must upload the {r.choice(SUBJECTS)} "
            f"project report at {r.choice(LINKS)} before {r.choice(DATES_ALT)}."
        ),
    ]


def _build_workshop_templates() -> list[Callable[[random.Random], str]]:
    return [
        lambda r: (
            f"A one-day hands-on workshop on {r.choice(WORKSHOP_TOPICS)} will be conducted on "
            f"{r.choice(EVENT_DATES)} at {r.choice(TIMES)} in {r.choice(LOCATIONS)}. "
            f"Interested students must register before {r.choice(DATES_LONG)} via {r.choice(LINKS)}."
        ),
        lambda r: (
            f"Department of {r.choice(DEPARTMENTS)} is organizing a technical seminar on {r.choice(WORKSHOP_TOPICS)} "
            f"by {r.choice(SPEAKERS)} on {r.choice(EVENT_DATES)} in {r.choice(LOCATIONS)}. "
            f"All {r.choice(SEMESTERS)} semester participants are encouraged to attend."
        ),
        lambda r: (
            f"Three-day bootcamp on {r.choice(WORKSHOP_TOPICS)} scheduled on {r.choice(EVENT_DATES)} at {r.choice(TIMES)}. "
            f"Bring your personal laptops with Python installed. Registration closes on {r.choice(DATES_ALT)}."
        ),
        lambda r: (
            f"IEEE Student Branch invites registrations for a practical webinar on {r.choice(WORKSHOP_TOPICS)} "
            f"led by {r.choice(SPEAKERS)}. Fill the Google Form at {r.choice(LINKS)} by {r.choice(DATES_LONG)}."
        ),
        lambda r: (
            f"Skill development training session on {r.choice(WORKSHOP_TOPICS)} will be held in {r.choice(LOCATIONS)} "
            f"on {r.choice(EVENT_DATES)} from {r.choice(TIMES)}. E-certificates will be issued to registered attendees."
        ),
        lambda r: (
            f"24-hour Campus Hackathon and Ideathon on {r.choice(WORKSHOP_TOPICS)} takes place on {r.choice(EVENT_DATES)} "
            f"in {r.choice(LOCATIONS)}. Teams of four must register before {r.choice(DATES_LONG)} at {r.choice(TIMES)}."
        ),
        lambda r: (
            f"Industry expert lecture on {r.choice(WORKSHOP_TOPICS)} by {r.choice(SPEAKERS)} from {r.choice(COMPANIES)} "
            f"is arranged on {r.choice(EVENT_DATES)} at {r.choice(TIMES)} in {r.choice(LOCATIONS)}. "
            f"Carry your college ID card."
        ),
        lambda r: (
            f"Hands-on certification workshop on {r.choice(WORKSHOP_TOPICS)} for {r.choice(BRANCH_GROUPS)} students: "
            f"register at {r.choice(LINKS)} before {r.choice(DATES_ALT)} and pay Rs. 200 registration fee."
        ),
        lambda r: (
            f"Faculty and student development program on {r.choice(WORKSHOP_TOPICS)} starts on {r.choice(EVENT_DATES)} "
            f"at {r.choice(LOCATIONS)}. Seats are limited to 60; confirm your seat via {r.choice(EMAILS)}."
        ),
        lambda r: (
            f"Open Coding Club session on {r.choice(WORKSHOP_TOPICS)} will be conducted in {r.choice(LOCATIONS)} "
            f"on {r.choice(EVENT_DATES)} at {r.choice(TIMES)}. No prior registration fee is required."
        ),
        lambda r: (
            f"Pre-symposium technical workshop covering {r.choice(WORKSHOP_TOPICS)} is scheduled on {r.choice(EVENT_DATES)}. "
            f"Students should complete the pre-workshop setup guide and register before {r.choice(DATES_LONG)}."
        ),
        lambda r: (
            f"Summer school orientation and lab demo on {r.choice(WORKSHOP_TOPICS)} hosted in {r.choice(LOCATIONS)} "
            f"on {r.choice(EVENT_DATES)} at {r.choice(TIMES)}. Contact {r.choice(EMAILS)} for queries."
        ),
        lambda r: (
            f"Weekend masterclass on {r.choice(WORKSHOP_TOPICS)} facilitated by {r.choice(SPEAKERS)} on "
            f"{r.choice(EVENT_DATES)}. Eligible {r.choice(SEMESTERS)} semester learners can sign up at {r.choice(LINKS)} "
            f"no later than {r.choice(DATES_ALT)}."
        ),
        lambda r: (
            f"Innovation Cell announces a design thinking and {r.choice(WORKSHOP_TOPICS)} workshop in {r.choice(LOCATIONS)} "
            f"on {r.choice(EVENT_DATES)} at {r.choice(TIMES)}. Bring a notebook and college ID card."
        ),
        lambda r: (
            f"Join the interactive lab session on {r.choice(WORKSHOP_TOPICS)} organized in collaboration with "
            f"{r.choice(COMPANIES)} on {r.choice(EVENT_DATES)}. Last date to enroll is {r.choice(DATES_LONG)}."
        ),
        lambda r: (
            f"Notice for {r.choice(BRANCH_GROUPS)} students: A project-building clinic on {r.choice(WORKSHOP_TOPICS)} "
            f"will be held in {r.choice(LOCATIONS)} on {r.choice(EVENT_DATES)} at {r.choice(TIMES)}."
        ),
        lambda r: (
            f"Tech Talk Series Episode 4: {r.choice(SPEAKERS)} will speak on {r.choice(WORKSHOP_TOPICS)} on "
            f"{r.choice(EVENT_DATES)} at {r.choice(TIMES)} in {r.choice(LOCATIONS)}. Attendance is mandatory for "
            f"{r.choice(SEMESTERS)} semester participants."
        ),
        lambda r: (
            f"Registration for the two-day hands-on lab on {r.choice(WORKSHOP_TOPICS)} closes on {r.choice(DATES_LONG)} "
            f"at {r.choice(TIMES)}. The event will be held on {r.choice(EVENT_DATES)} in {r.choice(LOCATIONS)}."
        ),
        lambda r: (
            f"National Science Day technical exhibition and {r.choice(WORKSHOP_TOPICS)} demo will take place "
            f"on {r.choice(EVENT_DATES)} in {r.choice(LOCATIONS)}. Submit team abstracts by {r.choice(DATES_ALT)}."
        ),
        lambda r: (
            f"Alumni mentorship workshop on {r.choice(WORKSHOP_TOPICS)} by {r.choice(SPEAKERS)} is scheduled on "
            f"{r.choice(EVENT_DATES)} at {r.choice(TIMES)}. Register at {r.choice(LINKS)} before {r.choice(DATES_LONG)}."
        ),
    ]


def _build_scholarship_templates() -> list[Callable[[random.Random], str]]:
    return [
        lambda r: (
            f"Eligible students must submit {r.choice(SCHOLARSHIPS)} applications before {r.choice(DATES_LONG)} "
            f"at {r.choice(TIMES)} through {r.choice(LINKS)}. Minimum CGPA of {r.choice(CGPAS)} is required."
        ),
        lambda r: (
            f"Scholarship Cell Circular: Applications are invited for the {r.choice(SCHOLARSHIPS)} scheme "
            f"providing financial assistance of Rs. 25,000 per year. Last date to apply online is {r.choice(DATES_ALT)}."
        ),
        lambda r: (
            f"Renewal notice for {r.choice(SCHOLARSHIPS)} beneficiaries: students of the {r.choice(BATCHES)} batch "
            f"with at least {r.choice(PERCENTAGES)} marks and no active backlogs must upload their marksheets before "
            f"{r.choice(DATES_LONG)}."
        ),
        lambda r: (
            f"Hard copy verification for {r.choice(SCHOLARSHIPS)} applicants will be conducted in {r.choice(LOCATIONS)} "
            f"on {r.choice(EVENT_DATES)} at {r.choice(TIMES)}. Bring income certificate, Aadhaar card, and "
            f"two passport-size photographs."
        ),
        lambda r: (
            f"Merit scholarship opportunity under {r.choice(SCHOLARSHIPS)}: {r.choice(BRANCH_GROUPS)} students "
            f"having CGPA >= {r.choice(CGPAS)} may apply via {r.choice(LINKS)} no later than {r.choice(DATES_LONG)}."
        ),
        lambda r: (
            f"Attention {r.choice(SEMESTERS)} semester fee-concession applicants: submit your {r.choice(SCHOLARSHIPS)} "
            f"acknowledgement slip and bonafide certificate at the {r.choice(LOCATIONS)} before {r.choice(DATES_ALT)}."
        ),
        lambda r: (
            f"Final deadline reminder for {r.choice(SCHOLARSHIPS)}: portal closes on {r.choice(DATES_LONG)} at "
            f"{r.choice(TIMES)}. Incomplete forms without bank passbook copies will be rejected."
        ),
        lambda r: (
            f"Students belonging to economically weaker sections with minimum {r.choice(PERCENTAGES)} aggregate "
            f"are advised to apply for {r.choice(SCHOLARSHIPS)} before {r.choice(DATES_LONG)}. Contact {r.choice(EMAILS)} "
            f"for attestation."
        ),
        lambda r: (
            f"Biometric e-KYC authentication for {r.choice(SCHOLARSHIPS)} recipients must be completed before "
            f"{r.choice(DATES_ALT)} at the {r.choice(LOCATIONS)}. Carry your Aadhaar card and college ID card."
        ),
        lambda r: (
            f"Fresh applications open for {r.choice(SCHOLARSHIPS)} worth INR 50,000 for deserving B.E. students "
            f"graduating in {r.choice(BATCHES)} with minimum CGPA {r.choice(CGPAS)}. Apply at {r.choice(LINKS)} "
            f"by {r.choice(DATES_LONG)}."
        ),
        lambda r: (
            f"Correction window for rejected {r.choice(SCHOLARSHIPS)} applications is open until {r.choice(DATES_LONG)}. "
            f"Upload valid caste certificate and semester grade cards on the portal."
        ),
        lambda r: (
            f"Special endowment scholarship sponsored by {r.choice(COMPANIES)} under {r.choice(SCHOLARSHIPS)} "
            f"awards Rs. 40,000 to top-ranking {r.choice(BRANCH_GROUPS)} students. Submit application forms by "
            f"{r.choice(DATES_ALT)}."
        ),
        lambda r: (
            f"Notice from Accounts and Scholarship Office: List of provisionally selected {r.choice(SCHOLARSHIPS)} "
            f"candidates is displayed in {r.choice(LOCATIONS)}. Submit bank mandate form before {r.choice(DATES_LONG)}."
        ),
        lambda r: (
            f"First-year and {r.choice(SEMESTERS)} semester female engineering students with {r.choice(PERCENTAGES)} "
            f"or above can apply for {r.choice(SCHOLARSHIPS)} before {r.choice(DATES_ALT)} via {r.choice(LINKS)}."
        ),
        lambda r: (
            f"All {r.choice(SCHOLARSHIPS)} awardees must verify their Aadhaar-seeded bank account details before "
            f"{r.choice(DATES_LONG)} at {r.choice(TIMES)} or email {r.choice(EMAILS)}."
        ),
        lambda r: (
            f"Tuition fee waiver and hostel subsidy applications for {r.choice(SCHOLARSHIPS)} close on "
            f"{r.choice(DATES_LONG)}. Attach attested marksheets and parent income certificate."
        ),
        lambda r: (
            f"Education loan interest subsidy and {r.choice(SCHOLARSHIPS)} helpdesk will operate in {r.choice(LOCATIONS)} "
            f"on {r.choice(EVENT_DATES)} from {r.choice(TIMES)}. Bring your fee receipt and ID card."
        ),
        lambda r: (
            f"Research and innovation fellowship grant under {r.choice(SCHOLARSHIPS)}: students of {r.choice(BATCHES)} "
            f"batch with CGPA >= {r.choice(CGPAS)} and zero backlogs should apply by {r.choice(DATES_ALT)}."
        ),
        lambda r: (
            f"Extended application window for {r.choice(SCHOLARSHIPS)}: submit online application before "
            f"{r.choice(DATES_LONG)} and drop the signed printout at {r.choice(LOCATIONS)}."
        ),
        lambda r: (
            f"Verification notice: Candidates who applied for {r.choice(SCHOLARSHIPS)} must confirm their "
            f"semester registration details before {r.choice(DATES_ALT)} at {r.choice(EMAILS)}."
        ),
    ]


def _build_general_templates() -> list[Callable[[random.Random], str]]:
    return [
        lambda r: (
            f"The {r.choice(LOCATIONS)} will remain closed on {r.choice(EVENT_DATES)} due to annual electrical "
            f"maintenance work. Regular services will resume the next working day."
        ),
        lambda r: (
            f"College Holiday Circular: The institute will observe a holiday on {r.choice(EVENT_DATES)} on account "
            f"of {r.choice(['a state public festival', 'Institute Foundation Day', 'a regional gazetted holiday', 'annual convocation preparations', 'cultural celebration'])}. "
            f"All classes and laboratories remain suspended."
        ),
        lambda r: (
            f"All {r.choice(SEMESTERS)} semester students must wear their college ID card visibly inside the "
            f"{r.choice(['Academic Block', 'Central Library', 'Laboratory Wing', 'Main Campus', 'Auditorium'])} "
            f"and follow the prescribed dress code effective from {r.choice(DATES_LONG)}. Entry without an ID card is not permitted."
        ),
        lambda r: (
            f"Library Book Return Notice: Students of {r.choice(SEMESTERS)} semester must return overdue textbooks "
            f"to the {r.choice(LOCATIONS)} before {r.choice(DATES_LONG)} to avoid late fines."
        ),
        lambda r: (
            f"Campus Wi-Fi and ERP portal maintenance will take place on {r.choice(EVENT_DATES)} from {r.choice(TIMES)}. "
            f"Network services may be temporarily unavailable during this window."
        ),
        lambda r: (
            f"Hostel mess fee payment notice for the upcoming academic term: pay hostel dues via {r.choice(LINKS)} "
            f"before {r.choice(DATES_LONG)} and submit the receipt at the hostel office."
        ),
        lambda r: (
            f"Annual Sports Day and Cultural Fest volunteer registration is open. Interested students can contact "
            f"the cultural coordinator in {r.choice(LOCATIONS)} before {r.choice(DATES_ALT)}."
        ),
        lambda r: (
            f"College bus route and timing update: Route 4 and Route 7 buses will depart 15 minutes earlier "
            f"effective from {r.choice(EVENT_DATES)}. Check updated stops on {r.choice(LINKS)}."
        ),
        lambda r: (
            f"Anti-Ragging Committee advisory: All {r.choice(SEMESTERS)} semester and junior students in "
            f"{r.choice(['hostel blocks', 'campus premises', 'department corridors', 'library zones', 'sports grounds'])} "
            f"are reminded that ragging in any form is strictly prohibited. Report incidents to {r.choice(EMAILS)}."
        ),
        lambda r: (
            f"Blood donation and free health check-up camp organized by NSS unit will take place in "
            f"{r.choice(LOCATIONS)} on {r.choice(EVENT_DATES)} from {r.choice(TIMES)}. Volunteers are welcome."
        ),
        lambda r: (
            f"Parking regulation notice: Two-wheelers must be parked only inside the designated student parking lot "
            f"near the main gate. Vehicles parked near {r.choice(LOCATIONS)} will be locked."
        ),
        lambda r: (
            f"Lost and Found Desk: A black laptop charger and a scientific calculator left in {r.choice(LOCATIONS)} "
            f"can be claimed from the security office with a valid college ID card."
        ),
        lambda r: (
            f"Parent-Teacher Meeting for {r.choice(SEMESTERS)} semester {r.choice(DEPARTMENTS)} students is scheduled "
            f"on {r.choice(EVENT_DATES)} at {r.choice(TIMES)} in {r.choice(LOCATIONS)}."
        ),
        lambda r: (
            f"Student ID card renewal and biometric update for the {r.choice(BATCHES)} batch will be held in "
            f"{r.choice(LOCATIONS)} before {r.choice(DATES_LONG)}. Carry one passport-size photograph."
        ),
        lambda r: (
            f"{r.choice(['Canteen', 'Central Stationery Store', 'Student Cafeteria', 'Photocopy Centre', 'Campus Bookshop'])} "
            f"working hours are extended till {r.choice(['6:30 PM', '7:00 PM', '7:30 PM', '8:00 PM', '8:30 PM'])} "
            f"during {r.choice(['December', 'January', 'the examination period', 'project evaluation week', 'this academic month'])} "
            f"for student convenience."
        ),
        lambda r: (
            f"Clean Campus Green Campus Drive: NSS volunteers from {r.choice(DEPARTMENTS)} will assemble near "
            f"{r.choice(LOCATIONS)} on {r.choice(EVENT_DATES)} at {r.choice(TIMES)}."
        ),
        lambda r: (
            f"College magazine editorial board invites original articles, poems and artwork from students. "
            f"Email submissions to {r.choice(EMAILS)} before {r.choice(DATES_ALT)}."
        ),
        lambda r: (
            f"Graduation Day rehearsal for outgoing {r.choice(BATCHES)} batch students will be held in "
            f"{r.choice(LOCATIONS)} on {r.choice(EVENT_DATES)} at {r.choice(TIMES)}. Collect convocation gowns early."
        ),
        lambda r: (
            f"Fire safety mock drill for staff and students across academic blocks is scheduled on {r.choice(EVENT_DATES)} "
            f"at {r.choice(TIMES)}. Follow instructions from floor wardens calmly."
        ),
        lambda r: (
            f"Digital notice board migration notice: Official circulars for Department of {r.choice(DEPARTMENTS)} "
            f"will henceforth be posted on {r.choice(LINKS)} as well as department notice boards."
        ),
    ]


def generate_dataset(
    notices_per_category: int = 100,
    seed: int = RANDOM_SEED,
) -> pd.DataFrame:
    """Generate a balanced, deduplicated synthetic dataset of academic notices."""
    rng = random.Random(seed)
    category_builders: dict[str, tuple[str, list[Callable[[random.Random], str]]]] = {
        "Placement": ("P", _build_placement_templates()),
        "Examination": ("E", _build_examination_templates()),
        "Assignment": ("A", _build_assignment_templates()),
        "Workshop": ("W", _build_workshop_templates()),
        "Scholarship": ("S", _build_scholarship_templates()),
        "General Announcement": ("G", _build_general_templates()),
    }

    records: list[dict[str, str]] = []
    seen_texts: set[str] = set()
    notice_counter = 1

    for category, (prefix, builders) in category_builders.items():
        n_groups = len(builders)
        per_group = notices_per_category // n_groups
        remainder = notices_per_category % n_groups

        for group_idx, builder in enumerate(builders, start=1):
            group_code = f"{prefix}{group_idx:02d}"
            target_count = per_group + (1 if group_idx <= remainder else 0)
            generated_for_group = 0
            attempts = 0

            while generated_for_group < target_count:
                attempts += 1
                if attempts > 200:
                    raise RuntimeError(
                        f"Could not generate {target_count} unique notices for {category}/{group_code}."
                    )
                text = " ".join(builder(rng).split())
                text_key = text.lower()
                if text_key in seen_texts:
                    continue
                seen_texts.add(text_key)
                records.append(
                    {
                        "notice_id": f"N{notice_counter:03d}",
                        "notice_text": text,
                        "category": category,
                        "template_group": group_code,
                        "source_type": "synthetic",
                    }
                )
                notice_counter += 1
                generated_for_group += 1

    df = pd.DataFrame(records)
    return df


def main() -> None:
    """Generate and save the raw academic notices CSV dataset."""
    df = generate_dataset(notices_per_category=100, seed=RANDOM_SEED)
    ensure_directory(RAW_DATASET_PATH.parent)
    df.to_csv(RAW_DATASET_PATH, index=False, encoding=FILE_ENCODING)

    print(f"Generated {len(df)} synthetic notices at: {RAW_DATASET_PATH}")
    print("Category distribution:")
    for category, count in df["category"].value_counts().items():
        print(f"  - {category}: {count}")
    print(f"Unique template groups: {df['template_group'].nunique()}")


if __name__ == "__main__":
    main()
