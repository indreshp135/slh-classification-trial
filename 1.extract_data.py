import re
from datetime import datetime
from typing import List, Dict, Any
from dataclasses import dataclass
import json

@dataclass
class Message:
    timestamp: str
    sender: str
    content: str

@dataclass
class Question:
    question_text: str
    messages: List[Message]

@dataclass
class StudentSession:
    student_email: str
    assignment: str
    questions: List[Question]

@dataclass
class CourseTranscript:
    course_name: str
    generated_date: str
    sessions: List[StudentSession]

def parse_transcript(file_path: str) -> CourseTranscript:
    """Parse the transcript file and extract structured data."""
    
    with open(file_path, 'r', encoding='utf-8') as f:
        content = f.read()
    
    # Extract course info
    course_match = re.search(r'Course: (.+)', content)
    date_match = re.search(r'Generated: (.+)', content)
    
    course_name = course_match.group(1) if course_match else ""
    generated_date = date_match.group(1) if date_match else ""
    
    # Split by student sections
    student_sections = re.split(r'={80,}\nStudent: ', content)[1:]  # Skip header
    
    sessions = []
    
    for section in student_sections:
        lines = section.split('\n')
        student_email = lines[0].strip()
        
        # Find assignment
        assignment_match = re.search(r'Assignment: (.+)', section)
        assignment = assignment_match.group(1) if assignment_match else ""
        
        # Split by questions
        question_sections = re.split(r'-{80,}\nQuestion: ', section)[1:]  # Skip header
        
        questions = []
        
        for q_section in question_sections:
            lines = q_section.split('\n')
            question_text = lines[0].strip()
            
            # Extract messages
            messages = []
            message_pattern = r'\[([^\]]+)\] (Student|AI-Tutor):\n(.+?)(?=\n\[|\n-{80}|\n={80}|$)'
            
            for match in re.finditer(message_pattern, q_section, re.DOTALL):
                timestamp = match.group(1)
                sender = match.group(2)
                content = match.group(3).strip()
                
                messages.append(Message(
                    timestamp=timestamp,
                    sender=sender,
                    content=content
                ))
            
            if messages:  # Only add if there are messages
                questions.append(Question(
                    question_text=question_text,
                    messages=messages
                ))
        
        if questions:  # Only add if there are questions
            sessions.append(StudentSession(
                student_email=student_email,
                assignment=assignment,
                questions=questions
            ))
    
    return CourseTranscript(
        course_name=course_name,
        generated_date=generated_date,
        sessions=sessions
    )

def transcript_to_dict(transcript: CourseTranscript) -> Dict[str, Any]:
    """Convert transcript to dictionary format."""
    return {
        'course_name': transcript.course_name,
        'generated_date': transcript.generated_date,
        'sessions': [
            {
                'student_email': session.student_email,
                'assignment': session.assignment,
                'questions': [
                    {
                        'question_text': q.question_text,
                        'messages': [
                            {
                                'timestamp': msg.timestamp,
                                'sender': msg.sender,
                                'content': msg.content
                            }
                            for msg in q.messages
                        ]
                    }
                    for q in session.questions
                ]
            }
            for session in transcript.sessions
        ]
    }

def count_student_messages(transcript: CourseTranscript) -> int:
    """Count total number of messages sent by students."""
    count = 0
    for session in transcript.sessions:
        for question in session.questions:
            count += sum(1 for msg in question.messages if msg.sender == 'Student')
    return count

# Example usage
if __name__ == "__main__":
    # Parse the transcript
    transcript = parse_transcript('unstructured_data/Genetics A00-transcripts.txt')
    
    # Convert to dictionary
    data = transcript_to_dict(transcript)
    
    # Save as JSON
    with open('transcript_structured.json', 'w', encoding='utf-8') as f:
        json.dump(data, f, indent=2)
    
    # Print summary
    print(f"Course: {transcript.course_name}")
    print(f"Generated: {transcript.generated_date}")
    print(f"Total students: {len(transcript.sessions)}")
    
    for session in transcript.sessions:
        print(f"\nStudent: {session.student_email}")
        print(f"Assignment: {session.assignment}")
        print(f"Questions answered: {len(session.questions)}")
        
        for i, question in enumerate(session.questions, 1):
            print(f"  Question {i}: {len(question.messages)} messages")
            
    print(f"\nTotal student messages: {count_student_messages(transcript)}")
            
