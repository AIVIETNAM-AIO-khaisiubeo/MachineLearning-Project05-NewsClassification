In this file, we will record the test we've thinked of on the 20 classes Linear SVM model.

## TEST GROUP 1: VERY SHORT TEXT
### I love Israel
 - Predicted: TALK.POLITICS.MIDEAST
 - Confidence: 46%
 - Remark: Strong keyword
  ### I love Volkswagen 
 - Predicted: SOC.RELIGION.CHRISTIAN
 - Confidence: 6.0%
 - Remark: maybe "I love" is usually used with I love God or so. But trying with modern approach give significantly better result (REC.AUTOS with 95.5%).
### update windows 8
 - Predicted: COMP.OS.MS-WINDOWS.MISC
 - Confidence: 34.8%
 - Remark: None
### NASA launch space shuttle
 - Predicted: SCI.SPACE
 - Confidence: 96.5%
 - Remark: Really strong keyword, with NASA and space shuttle be the flagship word for this category, and there is not much noises to be confused with.

## TEST GROUP 2: VERY LONG TEXTS

 ### In each of these sports, two teams play against each other by trying to manoeuvre the object of play, either a type of ball or a disk (such as a puck), into the opponent's goal using a hockey stick. Two notable exceptions use a straight stick and an open disk (still referred to as a puck) with a hole in the center instead. The first case is a style of floor hockey whose rules were codified in 1936 during the Great Depression by Canada's Sam Jacks. The second case involves a variant which was later modified in roughly the 1970s to make a related game that would be considered suitable for inclusion as a team sport in the newly emerging Special Olympics. The floor game of gym ringette, though related to floor hockey, is not a true variant because it was designed in the 1990s and modelled on the Canadian ice skating team sport of ringette, which was invented in Canada in 1963. Ringette was also invented by Sam Jacks, the same Canadian who codified the rules for the open disk style of floor hockey in 1936. Certain 'stick sports' which share general characteristics with the forms of hockey but are not generally referred to as hockey include sports that evolved outside the 'family' of hockey sports; these include the various versions of lacrosse developed from sports played by Native Americans and First Nations, and the Gaelic sports of hurling, camogie (in Ireland), and shinty (in Scotland).
 - Predicted: REC.SPORT.HOCKEY
 - Confidence: 61.7%
 - Remark: none

### The 16-team field for the inaugural 2006 tournament was pre-selected, featuring the countries judged to be the "best baseball-playing nations" in the world; no qualifying competition was held.[5] The tournament format featured round-robin group play in the first and second rounds, followed by single-elimination semifinals and finals. Japan then defeated Cuba 10–6 to be crowned the first champion of the World Baseball Classic. The next iteration of the tournament, taking place in 2009, featured the same 16 teams from 2006. However, the controversial round-robin format from 2006 was replaced by a modified double-elimination format for the first two rounds (the semifinals and final game remained single-elimination). The eight teams advancing from the first round were the same as in 2006, except for a "Cinderella" performance by the Netherlands, which twice defeated the Dominican Republic to reach the second round. Japan then emerged victorious for the second straight Classic, winning the final game over South Korea 5–3 in 10 innings.[6] In fact, the final series in 2006 and 2009 rank among the highest-rated sporting events in Japanese television history. The buildup to the 2013 tournament included a qualifying round for the first time, with the four lowest finishers from 2009 having to re-qualify against 12 additional teams. The round-robin format was revived for the tournament's first-round, while the second-round remained double-elimination. As a result, two new teams competed for the first time: (Brazil and Spain, respectively replacing Panama and South Africa). Although Chinese Taipei lost its 2−0 lead in Korea's three-run eighth-inning rally, and then lost the game, they emerged as winners of the pool and of the second-round berth since Korea's margin of victory was only one run. The tournament ended in an all-Caribbean championship game, with the Dominican Republic defeating Puerto Rico. In the final game, the Dominican Republic defeated Puerto Rico to become the first WBC champion from the Western Hemisphere, as well as the first team to complete the WBC with an undefeated record. The Dominican Republic completed the tournament with an 8–0 record, becoming the first undefeated team to win the WBC.[8] Robinson Canó was named the Most Valuable Player of the Classic after he batted 15-for-32 (.469), the most hits in tournament history.
 - Predicted: REC.SPORT.HOCKEY
 - Confidence: 11.3%
 - Remark: although hockey got the highest confidence, the correct target (baseball) is right after with confidence of 10.11%. When we change the granularity to 6 group, the guess is RECREATION with confidence score rises to 49.7%. This is a very important observation: too fine seperation makes similar groups compete for confidence, whereas uniting them all under one large groups aggregate their confidence.

### After just over a century of one-upmanship by motorcycle manufacturers, beginning with the 1894–1897 Hildebrand & Wolfmüller, the competition to create the fastest production motorcycle reached a truce, with the arrival of the 1999 Suzuki Hayabusa, that lasted about 8 years.[44][9][45][46] A gentlemen's agreement was made among the major motorcycle manufacturers to limit the speed of their machines to 300 km/h (186 mph), starting with 2000 models.[44][9][47]. After the 1999 Hayabusa sent shockwaves by exceeding the Honda CBR1100XX's record by more than 10 mph (16 km/h), and rumors and leaks from Kawasaki hinted that their upcoming 2000 Ninja ZX-12R would pass the 200 mph (322 km/h) milestone, some regulators and politicians in Europe called for an import ban against high speed motorcycles.[44] There were fears that there would be "an outbreak of illegal racing as riders try to break the 200 mph barrier".[48][49] To preempt regulation and avoid negative publicity, the manufacturers voluntarily ended the race to ever higher speeds. Sources vary as to whether this unofficial agreement is precise or only approximate, and whether it is defined as 300 km/h or as 186 mph, though the European and Japanese manufacturers normally use metric units. While Honda did announce that its motorcycles would not go faster than 300 km/h, Suzuki and Kawasaki would not speak on record about this issue.[50] The agreement between them and the other brands has never been officially acknowledged by the manufacturers, though media sources report it via unnamed informants, and by testing the top speed of motorcycles known to be capable of exceeding the arbitrary maximum.[50][51] So for 2000[9] models and later motorcycles, the question of which brand's bike was fastest could only be answered by tampering with the speed limiting system, meaning that it was no longer a contest between stock, production motorcycles, absolving the manufacturer of blame and letting those not quite as fast avoid losing face.[51] But the speed war continued underground, out of the spotlight, with fierce competition among enthusiasts of the "200 mph club", albeit with the slight technical modification necessary to bypass the speed limiter, separating that war from the ostensibly at-peace world of stock motorcycles.
 - Predicted: REC.MOTORCYCLES
 - Confidence: 30.1%
 - Remark: None

### A. God is a Spirit, infinite, eternal, and unchangeable, in his being, wisdom, power, holiness, justice, goodness, and truth. There are several ways to classify the attributes of God in a study of systematic theology. The way that I find most helpful is a way that one can discern even in this short answer. That is a division between the incommunicable attributes of God and the communicable attributes. Now this is not a neat and tidy division, as we will see. However, they are generally helpful. W. G. T. Shedd gives a helpful definition of these: “The incommunicable attributes are those that belong to God exclusively, so that there is nothing resembling them in a created spirit. They admit no degrees, but are divine by their very nature. Such are self-existence, simplicity, infinity, eternity, immutability. The communicable attributes are those which are possessed in a finite degree, more or less, by men and angels.”1 Whatever way one classifies the attributes of God, one thing we must not do is to make a division between those attributes that belong to God’s being, and then others that belong to his relationship to things (yet still inside himself). Classical theologians have divided between the essence of God (ad intra) and the works of God (ad extra); but we cannot begin talking like so many modern theologians do, as if God himself can be divided between those things that are essentially God and other things that God can will to be different in himself. God is a Spirit, infinite, eternal, and unchangeable, in his beingThe influence of Calvin on the Westminster Assembly is evident here in the first two attributes listed. In his Institutes, the Genevan Reformer had only really unpacked two divine attributes in his section on God: 1. the spirituality of God and 2. the infinity of God. Some take this in the wrong way. This has been taken in recent decades to imply a rejection of scholastic theology and its speculative method working through all of what God must be like. While it is true that Calvin had quite a bit to say about the impertinence of theological speculation,2 there is a more plausible explanation of his own treatment. Anyone who takes the trouble to read the Institutes, on through, will see that what the Reformer is doing is making an argument against the Roman use of idols, namely of icons or images. And what does that have to do with the spirituality of God and the infinity of God? It is simply that divine spirituality and infinity are the two attributes most directly lied about in the confining of God to an image. In other words, Calvin was doing less systematic theology and more polemical theology at this point. What does it mean that God is spirit or “a Spirit”? Jesus had said this in John 4:24, “God is Spirit.” This text is not referring to the person of the Holy Spirit, but rather what belongs to the divine essence. So Watson gives us a good answer to what it means: “By a spirit I mean, God is an immaterial substance, of a pure, subtile, unmixed essence, not compounded of body and soul, without all extension of parts. The body is a dreggish thing. The more spiritual God’s essence, the more noble and excellent it is.”3 Two other attributes that go together with this idea are divine immensity and omnipresence. Immensity belongs to God in his essence, whereas omnipresence is this same attribute in relation to creatures in space and time. Turretin says, “When God is said to ascend or descend, to go away or to come … it is not said with respect to his essence, but only to the absence or presence of his divine operations.”4 This is the fullness of divine spirituality: “the fullness of him who fills all in all” (Eph. 1:23). “Am I a God at hand, declares the Lord, and not a God far away? Can a man hide himself in secret places so that I cannot see him? declares the Lord. 
 - Predicted: SOC.RELIGION.CHRISTIAN
 - Confidence: 26.2%
 - Remark: Pretty low confidence, probably because overlap with talk.religion.misc and alt.atheism

## TEST GROUP 3: CODE SNIPPETS

```
bool quited = false;

void on_delete(Display * display, Window window)
{
    XDestroyWindow(display, window);
    quited = true;
}

extern int main(int argc, char *argv[])
{
    Display * display = XOpenDisplay(NULL);
    if (NULL == display) {
        fprintf(stderr, "Failed to initialize display");
        return EXIT_FAILURE;
    }

    Window root = DefaultRootWindow(display);
    if (None == root) {
        fprintf(stderr, "No root window found");
        XCloseDisplay(display);
        return EXIT_FAILURE;
    }

    Window window = XCreateSimpleWindow(display, root, 0, 0, 800, 600, 0, 0, 0xffffffff);
    if (None == window) {
        fprintf(stderr, "Failed to create window");
        XCloseDisplay(display);
        return EXIT_FAILURE;
    }

    XMapWindow(display, window);

    Atom wm_delete_window = XInternAtom(display, "WM_DELETE_WINDOW", False);
    XSetWMProtocols(display, window, & wm_delete_window, 1);

    XEvent event;
    while (!quited) {
        XNextEvent(display, &event);

        switch(event.type) {
        case ClientMessage:
            if(event.xclient.data.l[0] == wm_delete_window) {
                on_delete(event.xclient.display, event.xclient.window);
            }
            break;
        }
    }

    XCloseDisplay(display);

    return 0;
}
```
 - Predicted: COMP.WINDOWS.X
 - Confidence: 43.1%
 - Remark: script taken from a random github about window computer programming. However, the modern approach give significantly better confidence (99.5%). This implies that the text-cleaning phase / vectorization phase maybe the bottleneck.

```
#Define the values here
delay1="$1"
delay2="$2"
echo "Hello"
sleep "$delay1"
echo "World"
sleep "$delay2"
Echo "Linux is fun"
```
 - Predicted: COMP.WINDOWS.X
 - Confidence: 7.3%
 - Remark: Pretty low confidence, probably because this is a linux bash script, not a window. However, trying on the coarser 6 groups yields significantly better result (23.9% confidence). This again confirm that less specific target allow better guesses.

```
posts (id, root, user, content)
users (id, username)
following (user_id, followed)

SELECT posts.id, posts.content, users.id AS user_id, users.username
FROM posts
     LEFT JOIN users ON posts.user = users.id
WHERE LIMIT 10

SELECT posts.id, posts.content, users.id AS user_id, users.username
FROM following
     LEFT JOIN posts ON posts.user = '$userId' OR posts.user = following.followed
     LEFT JOIN users ON posts.user = users.id
WHERE (following.user_id = '$userId' OR following.user_id = NULL) LIMIT 10

SELECT posts.id, posts.content, users.id AS user_id, users.username
FROM posts
     LEFT JOIN following ON following.user_id = '$userId'
     LEFT JOIN users ON posts.user = users.id
WHERE (posts.user = '$userId' OR posts.user = following.followed)
LIMIT 10;
```
 - Predicted: COMP.WINDOWS.X
 - Confidence: 13.6%
 - Remark: When tried this script on modern approach, the model gave SCI.ELECTRONICS with pretty high confidence (35.5%).

## TEST GROUP 4: MODERN TEXT

### SpaceX caught its Starship upper stage Tuesday afternoon at the end of a daylong orbital flight and just more than 22 hours after catching the Super Heavy booster that helped power it about 171 miles (275 kilometers).
 - Predicted: SCI.SPACE
 - Confidence: 15.1%
 - Remark: Test with modern approach get far more better result (90.6%). This is because TF-IDF completely filter out the modern word, whereas sentence embeddings perform a better job vectorization the features.

### The iPhone 18 Pro Max doesn’t really look that different from the 17 Pro Max, but there are some pretty meaningful upgrades once you actually start using it. You get the new A20 Pro chip, much better battery life and charging, improved cooling, and probably the most interesting camera upgrade Apple has made in years: a variable aperture on the main camera. I’ve been using it as my everyday phone, so here’s my full take on the design, display, performance, cameras, iOS 27, battery life, and who should actually buy it.
 - Predicted: SCI.ELECTRONICS
 - Confidence: 11.3%
 - Remark: The presence of new vocab may confuse the algorithm. The modern approach give wrong guess: REC.AUTOS. However, changing 'iPhone 18 Pro Max' to 'Macbook' instantly shift the guess to the right track. Maybe cooling / battery / charging make this post similar to automotive post.

### Has anyone tried running Llama-3 on a single RTX 4090? The inference throughput is insane. Huang is really making the RAM price skyrocket for his AI race.
 - Predicted: COMP.SYS.MAC.HARDWARE
 - Confidence: 10.1%
 - Remark: The modern approach give COMP.SYS.IBM.PC.HARDWARE with higher (41.6%) confidence. They both agree when switch back to 6 groups.

## TEST GROUP 5: OFF TOPIC TEST

### Raclette is a really fun meal to share with friends and family, and what I love is that it is an stress-free dinner! There is no cooking in advance – except to boil some potatoes – and the preparation is limited to chopping up a few vegetables and plating up the cheese. In my family, we like to cook lots of vegetables on the raclette grill. Cheese and potatoes on its own can be quite heavy and filling, and I think the addition of grilled vegetables make it more of a complete meal. These days, we also like to cook sausages for the children, and sometimes I will buy a nice piece of beef fillet if we have guests joining us.
 - Predicted: SCI.MED
 - Confidence: 8%
 - Remark: Changing different granularities give different answers (Modern/20 give SCI.MED, LinSVM/6 give RELIGION, Modern/6 give RECREATION)

### A hundred agonies in black and white / from which his editor will pick out five or six / for Sunday’s supplement. The reader’s eyeballs prick / with tears between the bath and pre-lunch beers. / From the aeroplane he stares impassively at where / he earns his living and they do not care.
 - Predicted: REC.SPORT.BASEBALL
 - Confidence: 7.5%
 - Remark: switching to 6 group and both models point to recreation. Maybe somethings about supplement / sunday / beers trick the algorithms, although this poem is about war and blood.

### Denis Villeneuve’s Dune is, above all else, an adaptation. It is not “adapted from Dune by Frank Herbert,” it is “an adaptation of Dune by Frank Herbert” (or, rather, the first half of one), if you catch my drift. It is the 2020’s equivalent of Peter Jackson’s Lord of the Rings: an impressively executed, beautiful, well-acted movie that was never designed to be a standalone piece of film, but to bring to life a world-famous doorstopper. Thus I think it is fair for me to open this review with my relationship with Dune the book: I have none. I know very little about it except some cultural osmosis. I’ve never read it — in fact, I haven’t read much grown-up sci-fi, period. 
 - Predicted: TALK.RELIGION.MISC
 - Confidence: 7.7%
 - Remark: None
