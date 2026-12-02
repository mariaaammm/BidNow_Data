import re, json
from pathlib import Path

_DIR = Path(__file__).parent

def _load(filename):
    with open(_DIR / filename, encoding='utf-8') as f:
        return json.load(f)


_categories = _load('categories.json')
CATEGORIES = _categories['categories']
LISTING_TYPES = _categories['listing_types']
CONDITIONS = _categories['conditions']
KEYWORDS = _load('category_keywords.json')  

# More keywords: extra English words and Armenian words (Armenian script). They are added to the base list
for _extra in ('category_keywords_arm.json',):
    for _path, _words in _load(_extra).items():
        KEYWORDS[_path] = KEYWORDS[_path] + [w for w in _words if w not in KEYWORDS[_path]]

# Plurals that the simple rules cut wrongly
IRREGULAR = {
    'buses': 'bus', 'minibuses': 'minibus', 'gases': 'gas', 'lenses': 'lens', 'canvases': 'canvas',
    'tvs': 'tv', 'cds': 'cd', 'dvds': 'dvd', 'cvs': 'cv', 'djs': 'dj', 'rvs': 'rv', 'pcs': 'pc',
    'movies': 'movie', 'hoodies': 'hoodie', 'onesies': 'onesie', 'neckties': 'necktie',
    'beanies': 'beanie', 'cookies': 'cookie', 'smoothies': 'smoothie', 'walkies': 'walkie',
    'talkies': 'talkie', 'lingeries': 'lingerie',
    'shelves': 'shelf', 'scarves': 'scarf', 'calves': 'calf', 'knives': 'knife', 'leaves': 'leaf',
    'loaves': 'loaf', 'halves': 'half',
    'tomatoes': 'tomato', 'potatoes': 'potato', 'mangoes': 'mango',
    'children': 'child', 'mice': 'mouse', 'feet': 'foot', 'teeth': 'tooth',
}

# Words that end in "s" but are not plurals (the "s" must stay)
# Words of 3 letters or less and words ending in "ss" are checked below
EXCEPTIONS = {
    'plus', 'bonus', 'status', 'campus', 'focus', 'virus', 'cactus', 'citrus', 'genius',
    'canvas', 'news', 'series', 'species', 'chassis', 'atlas', 'bias', 'iris', 'tennis',
    'christmas', 'lens', 'lexus', 'asparagus', 'hummus', 'couscous',
}


NAMES_HY = _load('categories_arm.json')   # Armenian names of main, sub and leaf categories
MAIN_NAMES_HY = NAMES_HY['main']


def main_name_hy(label):
    '''
    Armenian name of the main category: 'Vehicles > Cars' -> 'Տրանսպորտ', 'Real Estate' -> 'Անշարժ գույք'
    '''
    main = str(label).split(' > ')[0]
    return MAIN_NAMES_HY.get(main, main)


def label_hy(label):
    '''
    Armenian version of a whole label: 'Vehicles > Cars' -> 'Տրանսպորտ > Մեքենաներ'.
    Works for 'Main', 'Main > Sub' and 'Main > Sub > Leaf'. An unknown name stays as it is.
    '''
    parts = str(label).split(' > ')
    out = [MAIN_NAMES_HY.get(parts[0], parts[0])]
    if len(parts) > 1:
        out.append(NAMES_HY['sub'].get(' > '.join(parts[:2]), parts[1]))
    if len(parts) > 2:
        out.append(NAMES_HY['leaf'].get(' > '.join(parts[:3]), parts[2]))
    return ' > '.join(out)


def flatten_category_hierarchy(categories=CATEGORIES):
    '''
    Returns (all_paths, flat_map)
    flat_map:  {'real estate > long term rentals': 'Real Estate', ...}
    all_paths: ['real estate > long term rentals', ...]   (lowercase 'main > sub')
    The sub category name alone is not unique ("Accessories", "Everything Else"), so the path is used
    '''
    flat_map = {}
    all_paths = []

    for main_cat, subs in categories.items():
        for sub_cat in subs:
            path = f'{main_cat} > {sub_cat}'.lower()
            flat_map[path] = main_cat
            all_paths.append(path)

    return all_paths, flat_map


def singular(word):
    '''
    Simple plural -> singular: accessories -> accessory, watches -> watch, jeans -> jean
    '''

    if word in IRREGULAR:
        return IRREGULAR[word]
    if len(word) <= 3 or word in EXCEPTIONS:
        return word
    if word.endswith('ies'):
        return word[:-3] + 'y'    # accessories -> accessory
    if word.endswith(('ches', 'shes', 'xes', 'sses')):
        return word[:-2]          # watches -> watch, dresses -> dress
    if word.endswith('s') and not word.endswith('ss'):
        return word[:-1]
    return word


def clean(text):
    '''
    'Cartier Wristwatches!' -> 'cartier wristwatch' (lowercase, only words, singular)
    '''
    text = str(text).lower()
    text = re.sub(r"['’]s\b", '', text)           # Children's -> children, Men's -> men
    text = text.replace("'", '').replace('’', '')  # kids' -> kids
    words = re.findall(r'\w+', text)

    return ' '.join(singular(w) for w in words)


# Clean the keywords once, not on every call
# A keyword with more words gives more points ("power tool" = 2, "tool" = 1)
CLEAN_KEYWORDS = {path: [(clean(kw), len(kw.split())) for kw in keywords]for path, keywords in KEYWORDS.items()}


def _classify_en(item):
    """
    Returns 'Main category > Sub category', 'Main category' or 'Other'.

    Every keyword found in the text adds points to its sub category and the sub
    category with the most points wins.
    If several sub categories of the SAME main category tie (for example "apartment"
    fits all Real Estate subs), only the main category is returned.
    If nothing matches, the result is 'Other'.
    """
    if item is None or item != item: # None or NaN
        return 'Other'

    text = ' ' + clean(item) + ' '  

    scores = {}
    for path, keywords in CLEAN_KEYWORDS.items():
        points = sum(p for kw, p in keywords if f' {kw} ' in text)
        if points:
            scores[path] = points

    if not scores:
        return 'Other'

    best = max(scores.values())
    winners = [path for path, points in scores.items() if points == best]

    mains = {path.split(' > ')[0] for path in winners}
    if len(winners) == 1:
        return winners[0]
    if len(mains) == 1:
        return mains.pop()
    return winners[0]


def classify(item, lang='en'):
    '''
    the result of the rules, with lang='hy' the category names are in Armenian:
    classify('toyota camry', lang='hy') -> 'Տրանսպորտ > Մեքենաներ'
    '''
    result = _classify_en(item)
    return label_hy(result) if lang == 'hy' else result


if __name__ == '__main__':
    for sample in ['iphone 13', 'cartier wristwatch', 'baby monitor', 'toyota camry 2015', '3 room apartment in yerevan', 'something strange']:
        print(f'{sample!r:32} -> {classify(sample)}')