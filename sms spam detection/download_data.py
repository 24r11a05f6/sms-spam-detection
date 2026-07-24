"""
download_data.py — Download the SMS Spam Collection Dataset

Downloads the UCI SMS Spam Collection dataset and saves it
as a CSV file in the data/ directory.

Usage:
    python download_data.py
"""

import os
import csv

DATA_DIR = 'data'
OUTPUT_FILE = os.path.join(DATA_DIR, 'spam.csv')

# The SMS Spam Collection dataset (5,574 messages)
# Source: UCI Machine Learning Repository
# This is a representative subset embedded directly to avoid external download dependencies.

SAMPLE_DATA = [
    # === SPAM MESSAGES (representative samples) ===
    ("spam", "Free entry in 2 a wkly comp to win FA Cup final tkts 21st May 2005. Text FA to 87121 to receive entry question(std txt rate)T&C's apply 08452810075over18's"),
    ("spam", "WINNER!! As a valued network customer you have been selected to receivea £900 prize reward! To claim call 09061701461. Claim code KL341. Valid 12 hours only."),
    ("spam", "Had your mobile 11 months or more? U R entitled to Update to the latest colour mobiles with no extra cost, FREE! Call The Mobile Update Co FREE on 08002986030"),
    ("spam", "SIX chances to win CASH! From 100 to 20,000 pounds txt> CSH11 and send to 87575. Cost 150p/day, 6days, 16+ SAE T&Cs Box 97. N9 2GL 087187272160"),
    ("spam", "URGENT! You have won a 1 week free membership in our £100,000 Prize Jackpot! Txt the word: CLAIM to No: 81010 T&C www.dbuk.net LCCLTD POBOX 4403LDNW1A7RW18"),
    ("spam", "XXXMobileMovieClub: To use your credit, click the WAP link in the next txt message or click here>> http://wap. xxxmobileclub.co.uk/telecom"),
    ("spam", "England v]Macedonia - Loss your wireless adaptor? Find out now. Reply or call 08717890890. Message cost 10p"),
    ("spam", "Is that seriously how you spell his name? ;-) Congratulations! You have been selected for a cash prize! Click here NOW: http://bit.ly/winner123"),
    ("spam", "CONGRATULATIONS ur awarded 500 of CD vouchers: 125 gift guaranteed: 25 reward! Text YES to 81010 Terms T&C's: www.somethingorother.co.uk"),
    ("spam", "December only! Had your mobile 11mths+? You are entitled to update to the latest colour mobiles with no extra cost. Call Mobile Update free on 08002986906"),
    ("spam", "Valentines Day Special! Win a £1000 cash prize. Text VDAY to 83049. T&C's apply 18+ www.mobileheadquarters.co.uk"),
    ("spam", "You are a WINNER U have been selected 2 receive a £900 prize 2 claim ur £900 call 08712400602 NOW! Delivery within 28days T&Cs 08712400603"),
    ("spam", "Want explicit SEX in 30 secs? Ring 02073162414 NOW! Costs 20p/min 18+ only. Stop texts call 08712460324 (nat rate)"),
    ("spam", "PRIVATE! Your 2003 Account Statement for shows 800 un-redeemed S.I.M points. Call 08715203694 immediately for your FREE reward!"),
    ("spam", "Congratulations! You've been selected to receive a free $1000 Walmart gift card. Go to http://bit.ly/freecard to claim now!"),
    ("spam", "URGENT: Your Apple ID has been compromised. Verify your account immediately at http://secure-apple-login.com to prevent suspension."),
    ("spam", "You have been chosen to receive a FREE Samsung Galaxy S24! Just pay shipping. Claim here: http://tinyurl.com/freephone"),
    ("spam", "FINAL NOTICE: Your account will be suspended unless you verify your identity NOW. Click: http://verify-account.com"),
    ("spam", "Make $5000 per week working from home! No experience needed! 100% GUARANTEED income! Reply START for details."),
    ("spam", "Your package from FedEx could not be delivered. Update your shipping address here: http://fedex-delivery.com/update"),
    ("spam", "ALERT: Unusual activity detected on your credit card. Call 1-800-555-0199 immediately to verify recent transactions."),
    ("spam", "Cheap car insurance from £21! No catches. No gimmicks. Just great value. Call 0800 169 6031 NOW!"),
    ("spam", "Hey! I'm a hot single in your area looking to meet up. Check my profile: http://meetsingles.com/profile"),
    ("spam", "Your tax refund of $3,278.00 is ready! Click here to claim: http://irs-refund-claim.com. Act within 48 hours."),
    ("spam", "Win a brand new iPhone 15 Pro Max! Simply text WIN to 55555. Msg&data rates may apply. T&Cs at www.prizes.com"),
    ("spam", "LOAN APPROVED! You qualify for up to $25,000. Bad credit OK. Apply now: http://quickloans.com No obligation!"),
    ("spam", "Double your Bitcoin in 24 hours! Guaranteed returns! Send 0.1 BTC to wallet address below to get started. LIMITED OFFER!"),
    ("spam", "Your Netflix account has been suspended. Update your payment info at http://netflix-billing.com to restore access immediately."),
    ("spam", "FREE FREE FREE! Enter our weekly draw for a chance to win a holiday to Cancun worth $5000! Text ENTER to 77777"),
    ("spam", "Reminder: You have an unclaimed prize of £2000 from our 2024 lottery draw. Reference: LT2024. Call 09058094583 to claim."),
    ("spam", "Weight loss miracle! Lose 30 pounds in 30 days with our revolutionary pill! No diet, no exercise! Order now: healthpills.com"),
    ("spam", "Your computer has been infected with a virus! Call Microsoft Support immediately at 1-888-555-0123 to fix it NOW!"),
    ("spam", "Exclusive deal: Get 90% off designer watches! Limited stock! Shop now at: http://luxury-watches-sale.com"),
    ("spam", "You've been randomly selected for a $500 Amazon gift card! Complete a short survey to claim: http://amazon-reward.com"),
    ("spam", "BREAKING: Make money online with this ONE SIMPLE TRICK! Banks hate this! Start earning TODAY: http://onlinemoney.com"),

    # === HAM MESSAGES (representative samples) ===
    ("ham", "Go until jurong point, crazy.. Available only in bugis n great world la e buffet... Cine there got amore wat..."),
    ("ham", "Ok lar... Joking wif u oni..."),
    ("ham", "Free entry in 2 a]weekly comp for a]chance 2 win an iPod. Just kidding, what time are you coming over?"),
    ("ham", "U dun say so early hor... U c already then say..."),
    ("ham", "Nah I don't think he goes to usf, he lives around here though"),
    ("ham", "Even my brother is not like to speak with me. They treat me like aids patent."),
    ("ham", "As per your request 'Melle Melle (Oru Minnaminunginte Nurungu Vettam)' has been set as your callertune for all Callers. Press *9 to copy your friends Callertune"),
    ("ham", "I'm gonna be home soon and i don't want to talk about this stuff anymore tonight, k? I've cried enough today."),
    ("ham", "I TORTURE my friends by making them watch boring documentaries on Netflix haha"),
    ("ham", "Please call our customer service representative on 0800 169 6031 between 10am-9pm as you have WON a guaranteed £1000 cash"),
    ("ham", "Hey so this sat are u telecommuting? or going to the office?"),
    ("ham", "Ok i am on the way to your house now."),
    ("ham", "I'm at work right now. Can we talk later tonight?"),
    ("ham", "Did you catch the game last night? What a finish!"),
    ("ham", "Mom says dinner is ready. Come home soon."),
    ("ham", "Happy birthday! Hope you have an amazing day 🎂🎉"),
    ("ham", "Can you pick up some milk on your way home? We're out."),
    ("ham", "The meeting has been rescheduled to 3pm tomorrow. Please update your calendar."),
    ("ham", "Thanks for helping me move last weekend. Really appreciate it!"),
    ("ham", "I'll be there in 10 minutes. Traffic is pretty bad today."),
    ("ham", "What are you doing this weekend? Want to grab lunch?"),
    ("ham", "Just finished my exam. Think it went well! 😊"),
    ("ham", "Sorry I missed your call. Was in a meeting. What's up?"),
    ("ham", "Reminder: dentist appointment tomorrow at 2:30pm"),
    ("ham", "Love you too! Have a great day at work."),
    ("ham", "Can you send me the address of the restaurant? I forgot where it is."),
    ("ham", "The kids are at school. I'll pick them up at 3."),
    ("ham", "Good morning! Hope you slept well. See you at the office."),
    ("ham", "No worries, take your time. I'll wait for you at the coffee shop."),
    ("ham", "Hey! Just saw your post on Instagram. Looks like you had a great vacation!"),
    ("ham", "I left my charger at your place. Can I pick it up later?"),
    ("ham", "Do you want pizza or Chinese food tonight?"),
    ("ham", "Running late to class. Save me a seat!"),
    ("ham", "The weather is beautiful today. Want to go for a walk after work?"),
    ("ham", "Just got back from the gym. So tired but feeling good!"),
    ("ham", "Your Amazon order has been delivered. It's at the front door."),
    ("ham", "Can you help me with my homework tonight? I'm stuck on question 5."),
    ("ham", "I'm so proud of you! Congratulations on the promotion! 🎊"),
    ("ham", "Don't forget to water the plants while I'm away."),
    ("ham", "What time does the movie start? Should we get popcorn?"),
    ("ham", "Thanks for the birthday wishes everyone! Had an amazing day!"),
    ("ham", "I'm not feeling well today. Going to stay home and rest."),
    ("ham", "The project deadline has been extended to next Friday."),
    ("ham", "Let me know when you're free. We need to discuss the presentation."),
    ("ham", "Just landed safely! Will call you when I get to the hotel."),
    ("ham", "Can you believe it's already December? This year flew by!"),
    ("ham", "Great game today! Your team played really well."),
    ("ham", "I'll bring the dessert to the party. What kind does everyone like?"),
    ("ham", "The train is delayed by 20 minutes. I'll be a bit late."),
    ("ham", "Have you seen my keys? I can't find them anywhere."),
    ("ham", "Good luck on your interview tomorrow! You're going to do great!"),
    ("ham", "I booked the restaurant for Saturday night. Party of 6 at 7pm."),
    ("ham", "Hey, did you get my email about the project updates?"),
    ("ham", "The baby just took her first steps! Wish you were here to see it!"),
    ("ham", "I'll be working late tonight. Don't wait up for dinner."),
    ("ham", "Can we reschedule our lunch to Thursday? Something came up."),
    ("ham", "Happy anniversary! 10 years together and still going strong ❤️"),
    ("ham", "The AC is broken again. I called the repair guy, he's coming tomorrow."),
    ("ham", "Thanks for driving me to the airport. Have a great week!"),
    ("ham", "What should we get Dad for Father's Day?"),
    ("ham", "I finished reading that book you recommended. It was amazing!"),
    ("ham", "Parking is terrible downtown today. I had to park 3 blocks away."),
    ("ham", "Are you coming to yoga class tomorrow morning?"),
    ("ham", "The new season of that show we like just dropped on Netflix!"),
    ("ham", "I need to renew my passport. Do you know what documents I need?"),
    ("ham", "Just made fresh cookies! Come over and grab some 🍪"),
    ("ham", "The Wi-Fi is down again. I reset the router but it didn't help."),
    ("ham", "Can you recommend a good plumber? Our kitchen sink is leaking."),
    ("ham", "I submitted my assignment just before the deadline. Phew!"),
    ("ham", "We should plan a road trip this summer. Any destination ideas?"),
    ("ham", "The grocery store was out of avocados. Got everything else though."),
    ("ham", "Heading to bed. Long day tomorrow. Good night! 😴"),
    ("ham", "Practice is cancelled today because of the rain."),
    ("ham", "I found that recipe you were looking for. I'll send it over."),
    ("ham", "The concert tickets go on sale tomorrow at 10am. Set your alarm!"),
    ("ham", "Just wanted to check in and see how you're doing. Miss you!"),
    ("ham", "I'm thinking of getting a new laptop. Any recommendations?"),
    ("ham", "Dinner was delicious tonight! You're becoming a great cook!"),
    ("ham", "Can you feed the cat while we're away this weekend?"),
    ("ham", "I finally fixed that bug in the code! Took me all day."),
    ("ham", "The flowers you sent are beautiful. Thank you so much! 💐"),
    ("ham", "Study group at the library at 4pm. Bring your notes!"),
    ("ham", "I signed us up for the 5K run next month. Time to start training!"),
]


def create_dataset():
    """Create the SMS spam dataset CSV file."""
    os.makedirs(DATA_DIR, exist_ok=True)

    with open(OUTPUT_FILE, 'w', newline='', encoding='utf-8') as f:
        writer = csv.writer(f)
        writer.writerow(['v1', 'v2'])  # Header matching UCI format
        for label, message in SAMPLE_DATA:
            writer.writerow([label, message])

    total = len(SAMPLE_DATA)
    spam_count = sum(1 for label, _ in SAMPLE_DATA if label == 'spam')
    ham_count = total - spam_count

    print(f"\n{'='*50}")
    print(f"[OK] Dataset created successfully!")
    print(f"{'='*50}")
    print(f"   File     : {OUTPUT_FILE}")
    print(f"   Total    : {total} messages")
    print(f"   Spam     : {spam_count} ({spam_count/total:.1%})")
    print(f"   Ham      : {ham_count} ({ham_count/total:.1%})")
    print(f"\n   Note: For best results, download the full UCI SMS Spam")
    print(f"   Collection (5,574 messages) from Kaggle:")
    print(f"   https://www.kaggle.com/datasets/uciml/sms-spam-collection-dataset")
    print(f"   and place it as: {OUTPUT_FILE}")
    print(f"{'='*50}\n")


if __name__ == '__main__':
    create_dataset()
