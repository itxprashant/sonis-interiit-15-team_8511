# Diversity of `clean` (1706 replies)

Model `sentence-transformers/paraphrase-multilingual-MiniLM-L12-v2`, masked-digit embeddings, clusters at cosine >= 0.85 (average linkage). "Twin" = another reply in the whole set at least that similar. Lower % and more clusters per row = more diverse.

## Whole replies as written: nearest-neighbour similarity

|  | rows | mean nearest | % with a twin >= 0.95 | % with a twin >= 0.9 | % with a twin >= 0.85 | clusters | clusters / rows | % of rows in a cluster of 3+ | biggest |
|---|---|---|---|---|---|---|---|---|---|
| all | 1706 | 0.76 | 0 | 2 | 10 | 1605 | 0.94 | 4 | 15 |
| slice abbr | 144 | 0.77 | 0 | 1 | 8 | 143 | 0.99 | 0 | 2 |
| slice balance | 638 | 0.78 | 0 | 1 | 9 | 616 | 0.97 | 2 | 4 |
| slice grid | 305 | 0.79 | 0 | 2 | 13 | 295 | 0.97 | 0 | 2 |
| slice legacy | 157 | 0.71 | 0 | 1 | 4 | 153 | 0.97 | 0 | 2 |
| slice real | 238 | 0.71 | 2 | 7 | 17 | 200 | 0.84 | 17 | 15 |
| slice trap | 224 | 0.76 | 0 | 0 | 9 | 219 | 0.98 | 0 | 2 |
| real: sangraha_ta | 60 | 0.64 | 3 | 3 | 7 | 55 | 0.92 | 8 | 5 |
| real: cucom_agent | 53 | 0.74 | 0 | 4 | 11 | 48 | 0.91 | 8 | 4 |
| real: cucom_user | 23 | 0.80 | 0 | 13 | 43 | 20 | 0.87 | 17 | 4 |
| real: comi_lid_test | 22 | 0.85 | 0 | 36 | 86 | 9 | 0.41 | 68 | 5 |
| real: tanglish | 20 | 0.62 | 0 | 0 | 0 | 20 | 1.00 | 0 | 1 |
| real: comi | 16 | 0.74 | 0 | 0 | 0 | 15 | 0.94 | 0 | 2 |
| real: setu | 12 | 0.72 | 0 | 0 | 0 | 12 | 1.00 | 0 | 1 |
| real: naamapadam_ta | 12 | 0.72 | 0 | 0 | 0 | 5 | 0.42 | 67 | 8 |
| real: hinglish_top | 11 | 0.62 | 0 | 0 | 0 | 11 | 1.00 | 0 | 1 |
| real: naamapadam_hi | 4 | 0.51 | 0 | 0 | 0 | 4 | 1.00 | 0 | 1 |
| real: phinc | 2 | 0.68 | 0 | 0 | 0 | 2 | 1.00 | 0 | 1 |
| real: massive_ta | 2 | 0.98 | 100 | 100 | 100 | 1 | 0.50 | 0 | 2 |
| real: cmu_dog | 1 | 0.65 | 0 | 0 | 0 | 1 | 1.00 | 0 | 1 |
| pair hi-en | 882 | 0.76 | 0 | 2 | 8 | 838 | 0.95 | 3 | 5 |
| pair ta-en | 824 | 0.76 | 0 | 2 | 13 | 768 | 0.93 | 4 | 15 |

## Digits masked (same template, different numbers counts as a twin)

|  | rows | mean nearest | % with a twin >= 0.95 | % with a twin >= 0.9 | % with a twin >= 0.85 | clusters | clusters / rows | % of rows in a cluster of 3+ | biggest |
|---|---|---|---|---|---|---|---|---|---|
| all | 1706 | 0.77 | 0 | 3 | 12 | 1605 | 0.94 | 4 | 15 |
| slice abbr | 144 | 0.77 | 0 | 0 | 7 | 143 | 0.99 | 0 | 2 |
| slice balance | 638 | 0.79 | 0 | 1 | 10 | 616 | 0.97 | 2 | 4 |
| slice grid | 305 | 0.78 | 0 | 1 | 12 | 295 | 0.97 | 0 | 2 |
| slice legacy | 157 | 0.73 | 0 | 1 | 6 | 153 | 0.97 | 0 | 2 |
| slice real | 238 | 0.74 | 3 | 13 | 24 | 200 | 0.84 | 17 | 15 |
| slice trap | 224 | 0.77 | 0 | 2 | 9 | 219 | 0.98 | 0 | 2 |
| real: sangraha_ta | 60 | 0.71 | 2 | 10 | 18 | 55 | 0.92 | 8 | 5 |
| real: cucom_agent | 53 | 0.74 | 0 | 4 | 15 | 48 | 0.91 | 8 | 4 |
| real: cucom_user | 23 | 0.79 | 0 | 0 | 26 | 20 | 0.87 | 17 | 4 |
| real: comi_lid_test | 22 | 0.86 | 0 | 64 | 86 | 9 | 0.41 | 68 | 5 |
| real: tanglish | 20 | 0.65 | 0 | 0 | 0 | 20 | 1.00 | 0 | 1 |
| real: comi | 16 | 0.77 | 0 | 0 | 12 | 15 | 0.94 | 0 | 2 |
| real: setu | 12 | 0.71 | 0 | 0 | 0 | 12 | 1.00 | 0 | 1 |
| real: naamapadam_ta | 12 | 0.89 | 42 | 67 | 75 | 5 | 0.42 | 67 | 8 |
| real: hinglish_top | 11 | 0.66 | 0 | 0 | 0 | 11 | 1.00 | 0 | 1 |
| real: naamapadam_hi | 4 | 0.56 | 0 | 0 | 0 | 4 | 1.00 | 0 | 1 |
| real: phinc | 2 | 0.69 | 0 | 0 | 0 | 2 | 1.00 | 0 | 1 |
| real: massive_ta | 2 | 0.98 | 100 | 100 | 100 | 1 | 0.50 | 0 | 2 |
| real: cmu_dog | 1 | 0.65 | 0 | 0 | 0 | 1 | 1.00 | 0 | 1 |
| pair hi-en | 882 | 0.78 | 0 | 2 | 10 | 838 | 0.95 | 3 | 5 |
| pair ta-en | 824 | 0.76 | 1 | 4 | 14 | 768 | 0.93 | 4 | 15 |

## Largest clusters

- **15 replies**, slices {'real': 15}, sources {'naamapadam_ta': 8, 'sangraha_ta': 5}: 'com என்ற மின்னஞ்சல் முகவரிக்கு அல்லது 0416-2290348 அல்லது 98438-90557 ஆகிய எண்களில் தொடர்பு கொண்டு தங்களது விவ'
- **5 replies**, slices {'real': 5}, sources {'comi_lid_test': 5}: 'यह ट्रेन बंगलौर सिटी जंक्शन रेलवे स्टेशन (स्टेशन कोड:SBC) से 08:10PM बजे छूटती है और मुंबई छ. शिवाजी टर्मिनस र'
- **4 replies**, slices {'real': 4}, sources {'comi_lid_test': 4}: 'यह ट्रेन भुवनेश्वर रेलवे स्टेशन (स्टेशन कोड:BBS) से 07:20AM बजे छूटती है और लोकमान्य तिलक टर्मिनस रेलवे स्टेशन'
- **4 replies**, slices {'real': 4}, sources {'cucom_user': 4}: 'mera account number hai 7003365060... itna lamba number yaad rakhna bhi problem hai. and mobile number is 7911'
- **4 replies**, slices {'real': 4}, sources {'cucom_agent': 4}: 'Okay, account number XXX1234 aur registered mobile number 7477616508. Sirf ek minute dijiye, hum check kar rah'
- **4 replies**, slices {'balance': 4}, sources {'gemma': 4}: 'Check பண்ணுங்க, இந்த medicine-ஐ 0-0-1 dose-ல 4-5 days வரைக்கும் எடுக்கணும்னு doctor சொல்லிருக்காரு, இது correc'
- **3 replies**, slices {'real': 3}, sources {'comi_lid_test': 3}: 'यह ट्रेन पर्ताप्गढ़ जंक्शन रेलवे स्टेशन (स्टेशन कोड:PBH) से 05:00PM बजे छूटती है और पुरानी दिल्ली रेलवे स्टेशन'
- **3 replies**, slices {'real': 3}, sources {'comi_lid_test': 3}: 'यह ट्रेन चेन्नई सेंट्रल रेलवे स्टेशन (स्टेशन कोड:MAS) से 05:30PM बजे छूटती है और जयपुर रेलवे स्टेशन (स्टेशन को'
- **3 replies**, slices {'real': 3}, sources {'sangraha_ta': 2, 'naamapadam_ta': 1}: '"ஜாய் ஓட் டு" - 1783 ல் அவர் 1785 இல் "சதியாலோசனை லவ்" நாடகம் "ஜெனோவாவில் Fiesco அல்லூஸன்" எழுதினார்.'
- **3 replies**, slices {'grid': 2, 'trap': 1}, sources {'gemma': 3}: 'Rs 25 lakh ka loan approve ho gaya hai Shruti. Aapke account 94868726783 mein paise bhej diye hain. Kisi bhi d'
- **3 replies**, slices {'grid': 1, 'balance': 2}, sources {'gemma': 3}: 'ஓகே உங்க plan-க்கு ரூ.400 pay பண்ண 336123 otp-ய use பண்ணுங்க இல்லனா 080-2650 3914 number-க்கு call பண்ணுங்க'
- **3 replies**, slices {'grid': 1, 'trap': 1, 'balance': 1}, sources {'gemma': 3}: 'சிவா, உங்கள் consumer ID 717712496-ல இருந்து ₹24,448 arrears-க்காக deduct ஆகியிருக்கு. இந்த transaction 4:10 ம'
- **3 replies**, slices {'balance': 3}, sources {'gemma': 3}: 'Sorry sir, toh summary yeh hai ki 1ST visit ke baad aapka 7वां instalment payment 6046922497@upi par pending h'
- **3 replies**, slices {'balance': 3}, sources {'gemma': 3}: 'சரி, உங்க policy & payment details-ஐ check பண்ணுங்க. sneha.k@ybl UPI-க்கு 7 days-குள்ள amount credit ஆயிடும், '
- **2 replies**, slices {'real': 2}, sources {'comi': 2}: 'Modiji Amara 15 lakh nu su thayu... 15 lakh ?! Humare 15 lakh ka kya hua Pradhan mantri shree Modi ji !'

## Most common two-word openers

- abbr: abhi aapka (3), kya main (3), bad news (3), good news, (3), good news (3)
- balance: sir, aapka (12), இன்னைக்கு உங்க (11), ji bilkul, (10), sorry for (9), haan ji, (9)
- grid: sorry for (5), ji bilkul, (4), sir, sorry (3), sorry dr. (3), madam prof. (3)
- legacy: உங்க bike (3), aapke account (2), aapki flight (2), aapke vehicle (2), உங்க order (2)
- real: यह ट्रेन (19), mera account (7), okay, i (5), theek hai, (3), mera mobile (2)
- trap: haan ji, (7), good news! (4), sorry for (4), good news, (4), ji bilkul, (4)

## Cap of 3 per cluster at embedding cosine >= 0.78 and lexical >= 0.5 (real-corpus and legacy rows)

would remove 16 of 395 candidate replies ({'real': 16}).

