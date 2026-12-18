"""AI-drafted own questions. Each question has a quote and an approximate time.

eval/build_own_questions.py checks every quote against the AMI reference and
takes the exact time span from the matching reference segment. For an
unanswerable question the script checks that none of `absent` occurs in the
whole reference transcript. Needs Aditya spot-check.
"""

# (meeting, question, quote, near_seconds, gold answer)
ANSWERABLE = [
    # ---- ES2004a
    ("ES2004a", "What selling price does the project manager give for the remote control?", "selling price at twenty five Euros", 565, "Twenty five Euros."),
    ("ES2004a", "How much does it cost to produce the remote control?", "production cost's at twelve fifty", 615, "Twelve fifty (Euros)."),
    ("ES2004a", "Which animal did the user interface designer draw and which qualities did he name?", "it's loyal and third thing it's got intuition", 340, "A dog: best friend, loyal, intuition."),
    ("ES2004a", "Why did the marketing person suggest a menu display on the remote control?", "you can press a key and it gives you a menu", 785, "Mobile phones show a menu when you press a key; a small LCD menu display could work on a remote control."),
    ("ES2004a", "Why did the project manager doubt the flip top idea?", "I think that's a cost thing", 950, "She thought it would cost too much."),
    ("ES2004a", "What did the marketing person suggest for older users?", "an extra button that you press for large print", 905, "An extra button for large print."),
    ("ES2004a", "What did the industrial designer say about the company slogan on the website?", "we put the fashion into electronics", 1000, "The company puts the fashion into electronics."),
    # ---- IS1009a
    ("IS1009a", "What is the name of the project manager?", "I am Betty. I am the project manager", 110, "Betty."),
    ("IS1009a", "What selling price is stated for the remote control?", "selling price is supposed to be twenty five Euro", 370, "Twenty five Euro."),
    ("IS1009a", "What production cost is the team told to stay under?", "should be less than twelve fifty Euro", 390, "Less than twelve fifty Euro."),
    ("IS1009a", "What does the user interface designer want the size and purpose of the remote to be?", "all the remote should be very compact", 465, "Very compact and multi-purpose, for example also controlling the house temperature."),
    ("IS1009a", "What does the marketing person suggest to help people who lose their remote control?", "if it beeps when you clap", 545, "The remote beeps when you clap."),
    ("IS1009a", "Why does the project manager not like voice or clapping for the sound signal?", "voice or clapping it's not specific enough", 650, "He thinks it is not specific enough; he prefers a sensor."),
    ("IS1009a", "Which animal did the marketing person draw on the white board?", "I've a very fat cat", 315, "A cat."),
    # ---- TS3003a
    ("TS3003a", "For which company do the participants work?", "we're working for Real Reaction", 120, "Real Reaction."),
    ("TS3003a", "What is the maximum production cost per remote control?", "production cost um can be maximal twelve and a half Euros", 1155, "Twelve and a half Euros."),
    ("TS3003a", "What selling price is given for the remote control?", "selling price is uh twenty five Euros", 1115, "Twenty five Euros."),
    ("TS3003a", "Why does the marketing person want one remote control for all devices?", "it would be best to just make one remote control that can operate them all", 1275, "He has many remote controls at home (TV, video recorder, DVD player)."),
    ("TS3003a", "What extra feature did the marketing person suggest about batteries?", "put a battery status display on it", 1405, "A battery status display."),
    ("TS3003a", "How many devices can the project manager's remote at home control?", "program I think eight different devices", 1290, "Eight different devices."),
    ("TS3003a", "What characteristic did the project manager give for the dolphin?", "It lives for the fun", 705, "It lives for the fun."),
    # ---- EN2002a
    ("EN2002a", "Why did the group prefer a button to a right-click menu for speaker characterisation?", "I guess a button button makes a bit more sense", 210, "A button is more visible and more obvious to the user."),
    ("EN2002a", "Why can the speaker characterisation pop-up not open on left-click?", "so we can't put it on left-click", 165, "Left-click already highlights the speech."),
    ("EN2002a", "What does the speaker say about the Java windowing toolkit?", "bit of a cripple with Java's windowing", 685, "It is a bit of a cripple."),
    ("EN2002a", "What problem does the speaker have when he reads the XML files?", "I'm having trouble putting it anywhere else", 1100, "He can remove the XML but cannot put the data anywhere else."),
    ("EN2002a", "How does the existing browser find the transcript files?", "does an N_X_T_ search for the string", 1295, "It runs an NXT search for a string in the files."),
    ("EN2002a", "Where and when do the speakers plan to meet?", "We could three thirty in the in the computer room", 1905, "At three thirty in the computer room."),
    ("EN2002a", "Which three transcript versions did the speaker suggest?", "meeting without disfluencies", 795, "Full meeting, meeting without disfluencies, and summarised."),
]

# (meeting, question, absent terms)
UNANSWERABLE = [
    ("ES2004a", "What battery type does the remote control use?", ["battery", "batteries"]),
    ("ES2004a", "How long is the warranty period of the remote control?", ["warranty", "guarantee"]),
    ("ES2004a", "Who will design the packaging of the remote control?", ["packag"]),
    ("IS1009a", "What battery life does the team want?", ["battery", "batteries"]),
    ("IS1009a", "Which retailer will sell the remote control?", ["retailer", "retailers"]),
    ("IS1009a", "How long is the warranty period?", ["warranty", "guarantee"]),
    ("TS3003a", "In which country will the product be sold first?", ["country", "countries"]),
    ("TS3003a", "Which supplier makes the infra-red parts?", ["supplier", "suppliers"]),
    ("TS3003a", "What is the warranty period of the remote control?", ["warranty", "guarantee"]),
    ("EN2002a", "Which database software does the meeting browser use?", ["database", "mysql", "postgres", "oracle"]),
    ("EN2002a", "How many people took part in the user study?", ["user study", "participants"]),
    ("EN2002a", "How much money does the project budget hold?", ["budget", "funding", "funded"]),
]

# Cross-meeting: (question, [(meeting, quote, near)], answer)  gold in several meetings
CROSS = [
    ("In which recordings does somebody say that the selling price is twenty five Euros?",
     [("ES2004a", "selling price at twenty five Euros", 565), ("IS1009a", "selling price is supposed to be twenty five Euro", 370),
      ("TS3003a", "selling price is uh twenty five Euros", 1115)], "ES2004a, IS1009a and TS3003a."),
    ("In which recordings does somebody mention a profit aim of fifty million Euros?",
     [("ES2004a", "profit aim is fifty million Euros", 625), ("IS1009a", "profit aim for the company is fifty million Euro", 380),
      ("TS3003a", "profit aim is fifty million Euros", 1130)], "ES2004a, IS1009a and TS3003a."),
    ("Which recordings contain a drawing exercise with an animal on the white board?",
     [("ES2004a", "draw our favourite animal on the white board", 175), ("IS1009a", "participant can draw their favourite animal", 265),
      ("TS3003a", "going to draw a animal", 460)], "ES2004a, IS1009a and TS3003a."),
    ("What maximum production cost do the product meetings give?",
     [("ES2004a", "production cost's at twelve fifty", 615), ("IS1009a", "should be less than twelve fifty Euro", 390),
      ("TS3003a", "production cost um can be maximal twelve and a half Euros", 1155)], "Twelve fifty Euros."),
    ("In which recording did someone suggest a battery status display?",
     [("TS3003a", "put a battery status display on it", 1405)], "TS3003a."),
    ("In which recording do the speakers talk about the Java windowing toolkit?",
     [("EN2002a", "bit of a cripple with Java's windowing", 685)], "EN2002a."),
]

# Cross-meeting unanswerable: (question, absent terms)
CROSS_UNANSWERABLE = [
    ("In which recording do the speakers discuss the budget for television advertising?", ["advertis", "commercial"]),
]
