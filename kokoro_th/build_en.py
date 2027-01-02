"""th_en.json: English words as Thai people say them, written in Thai and read with the Thai dictionary.
Our own list (CC0). Words that are not here fall back to the English rules of FastThaiG2P.   python kokoro_th/build_en.py"""
import json
import os
import re
import sys

W = """
iphone=ไอโฟน ipad=ไอแพด imac=ไอแมค macbook=แมคบุ๊ก mac=แมค macos=แมคโอเอส airpods=แอร์พอด apple=แอปเปิล android=แอนดรอยด์ samsung=ซัมซุง galaxy=กาแล็กซี huawei=หัวเว่ย
oppo=ออปโป้ vivo=วีโว่ xiaomi=เสียวหมี่ sony=โซนี่ nokia=โนเกีย canon=แคนนอน nikon=นิคอน intel=อินเทล nvidia=เอ็นวิเดีย dell=เดลล์ acer=เอเซอร์ asus=เอซุส lenovo=เลอโนโว
facebook=เฟซบุ๊ก messenger=เมสเซนเจอร์ instagram=อินสตาแกรม line=ไลน์ twitter=ทวิตเตอร์ youtube=ยูทูบ youtuber=ยูทูบเบอร์ tiktok=ติ๊กต็อก google=กูเกิล gmail=จีเมล whatsapp=วอตส์แอปป์ telegram=เทเลแกรม
netflix=เน็ตฟลิกซ์ spotify=สปอติฟาย zoom=ซูม microsoft=ไมโครซอฟท์ windows=วินโดวส์ excel=เอ็กเซล word=เวิร์ด powerpoint=พาวเวอร์พอยต์ chrome=โครม safari=ซาฟารี firefox=ไฟร์ฟ็อกซ์ linux=ลินุกซ์
amazon=แอมะซอน shopee=ช้อปปี้ lazada=ลาซาด้า grab=แกร็บ lineman=ไลน์แมน foodpanda=ฟู้ดแพนด้า uber=อูเบอร์ alibaba=อาลีบาบา tesla=เทสลา toyota=โตโยต้า honda=ฮอนด้า nissan=นิสสัน mazda=มาสด้า
isuzu=อีซูซุ suzuki=ซูซูกิ yamaha=ยามาฮ่า benz=เบนซ์ mercedes=เมอร์เซเดส ford=ฟอร์ด starbucks=สตาร์บัคส์ pepsi=เป๊ปซี่ coke=โค้ก nike=ไนกี้ adidas=อาดิดาส disney=ดิสนีย์ marvel=มาร์เวล
chatgpt=แชตจีพีที gemini=เจมิไน claude=โคลด openai=โอเพ่นเอไอ bitcoin=บิตคอยน์ covid=โควิด wifi=ไวไฟ wi-fi=ไวไฟ bluetooth=บลูทูธ e-mail=อีเมล email=อีเมล emails=อีเมล mail=เมล
internet=อินเทอร์เน็ต online=ออนไลน์ offline=ออฟไลน์ website=เว็บไซต์ web=เว็บ site=ไซต์ server=เซิร์ฟเวอร์ computer=คอมพิวเตอร์ notebook=โน้ตบุ๊ก laptop=แล็ปท็อป tablet=แท็บเล็ต smartphone=สมาร์ตโฟน
smart=สมาร์ต phone=โฟน mobile=โมบาย software=ซอฟต์แวร์ hardware=ฮาร์ดแวร์ app=แอป apps=แอป application=แอปพลิเคชัน download=ดาวน์โหลด upload=อัปโหลด update=อัปเดต upgrade=อัปเกรด install=อินสตอลล์
login=ล็อกอิน logout=ล็อกเอาต์ log=ล็อก password=พาสเวิร์ด username=ยูสเซอร์เนม user=ยูสเซอร์ admin=แอดมิน account=แอ็กเคานต์ link=ลิงก์ click=คลิก double=ดับเบิล enter=เอ็นเทอร์ shift=ชิฟต์ delete=ดีลีต
file=ไฟล์ files=ไฟล์ folder=โฟลเดอร์ copy=ก๊อปปี้ paste=เพสต์ save=เซฟ print=พรินต์ printer=พรินเตอร์ scan=สแกน scanner=สแกนเนอร์ keyboard=คีย์บอร์ด mouse=เมาส์ monitor=มอนิเตอร์ screen=สกรีน
code=โค้ด coding=โค้ดดิ้ง program=โปรแกรม programmer=โปรแกรมเมอร์ developer=ดีเวลอปเปอร์ data=ดาต้า database=ดาต้าเบส cloud=คลาวด์ digital=ดิจิทัล error=เออร์เรอร์ bug=บั๊ก backup=แบ็กอัป version=เวอร์ชัน
battery=แบตเตอรี่ camera=คาเมรา video=วิดีโอ clip=คลิป audio=ออดิโอ podcast=พอดแคสต์ live=ไลฟ์ stream=สตรีม streaming=สตรีมมิ่ง channel=แชนเนล content=คอนเทนต์ creator=ครีเอเตอร์ post=โพสต์ share=แชร์
like=ไลก์ comment=คอมเมนต์ follow=ฟอลโลว์ tag=แท็ก hashtag=แฮชแท็ก story=สตอรี่ chat=แชต group=กรุ๊ป page=เพจ profile=โปรไฟล์ status=สเตตัส feed=ฟีด review=รีวิว influencer=อินฟลูเอนเซอร์
game=เกม games=เกม gamer=เกมเมอร์ player=เพลเยอร์ team=ทีม coach=โค้ช score=สกอร์ goal=โกล football=ฟุตบอล basketball=บาสเกตบอล tennis=เทนนิส golf=กอล์ฟ gym=ยิม fitness=ฟิตเนส yoga=โยคะ marathon=มาราธอน
meeting=มีตติ้ง project=โปรเจกต์ manager=แมเนเจอร์ office=ออฟฟิศ report=รีพอร์ต presentation=พรีเซนเทชัน present=พรีเซนต์ plan=แพลน planning=แพลนนิ่ง deadline=เดดไลน์ budget=บัดเจต team=ทีม teamwork=ทีมเวิร์ก
marketing=มาร์เก็ตติ้ง market=มาร์เก็ต business=บิซิเนส startup=สตาร์ตอัป brand=แบรนด์ branding=แบรนดิ้ง sale=เซล sales=เซลส์ promotion=โปรโมชัน promote=โปรโมต discount=ดิสเคานต์ voucher=เวาเชอร์ coupon=คูปอง
order=ออเดอร์ delivery=เดลิเวอรี่ shop=ช็อป shopping=ช็อปปิ้ง store=สโตร์ center=เซ็นเตอร์ central=เซ็นทรัล mall=มอลล์ plaza=พลาซ่า supermarket=ซูเปอร์มาร์เก็ต lotus=โลตัส tops=ท็อปส์ stock=สต็อก
credit=เครดิต debit=เดบิต card=การ์ด cash=แคช bank=แบงก์ banking=แบงกิ้ง mobile=โมบาย dollar=ดอลลาร์ baht=บาท euro=ยูโร yen=เยน percent=เปอร์เซ็นต์ invoice=อินวอยซ์ service=เซอร์วิส customer=คัสตอมเมอร์ support=ซัปพอร์ต
company=คอมพานี partner=พาร์ตเนอร์ boss=บอส staff=สตาฟ training=เทรนนิ่ง train=เทรน trainer=เทรนเนอร์ trainee=เทรนนี workshop=เวิร์กช็อป seminar=เซมินาร์ conference=คอนเฟอเรนซ์ course=คอร์ส class=คลาส
hotel=โฮเทล resort=รีสอร์ต check-in=เช็กอิน checkin=เช็กอิน check-out=เช็กเอาต์ checkout=เช็กเอาต์ check=เช็ก booking=บุ๊กกิ้ง lobby=ล็อบบี้ airport=แอร์พอร์ต terminal=เทอร์มินัล taxi=แท็กซี่ bus=บัส tour=ทัวร์ trip=ทริป
passport=พาสปอร์ต visa=วีซ่า ticket=ทิกเก็ต sky=สกาย station=สเตชัน line=ไลน์ bangkok=แบงค็อก thailand=ไทยแลนด์ thai=ไทย phuket=ภูเก็ต pattaya=พัทยา chiang=เชียง mai=ใหม่ siam=สยาม paragon=พารากอน
english=อิงลิช japan=เจแปน korea=โคเรีย china=ไชน่า singapore=สิงคโปร์ america=อเมริกา london=ลอนดอน paris=ปารีส tokyo=โตเกียว york=ยอร์ก
coffee=คอฟฟี่ cafe=คาเฟ่ latte=ลาเต้ espresso=เอสเปรสโซ่ cappuccino=คาปูชิโน่ americano=อเมริกาโน่ mocha=มอคค่า tea=ที milk=มิลก์ cake=เค้ก bread=เบรด pizza=พิซซ่า burger=เบอร์เกอร์ steak=สเต๊ก salad=สลัด
buffet=บุฟเฟต์ menu=เมนู food=ฟู้ด snack=สแน็ก beer=เบียร์ wine=ไวน์ cocktail=ค็อกเทล vitamin=วิตามิน clinic=คลินิก protein=โปรตีน diet=ไดเอต calorie=แคลอรี
music=มิวสิก concert=คอนเสิร์ต album=อัลบั้ม song=ซอง band=แบนด์ rock=ร็อก pop=ป๊อป jazz=แจ๊ส dj=ดีเจ mv=เอ็มวี k-pop=เคป๊อป movie=มูฟวี่ series=ซีรีส์ show=โชว์ star=สตาร์ fan=แฟน fanclub=แฟนคลับ idol=ไอดอล
fashion=แฟชั่น style=สไตล์ design=ดีไซน์ designer=ดีไซเนอร์ model=โมเดล size=ไซซ์ free=ฟรี premium=พรีเมียม pro=โปร max=แม็กซ์ plus=พลัส mini=มินิ ultra=อัลตรา lite=ไลต์ air=แอร์ new=นิว super=ซูเปอร์ hot=ฮอต
ok=โอเค okay=โอเค hello=เฮลโหล hi=ไฮ bye=บาย sorry=ซอร์รี่ thank=แธงก์ thanks=แธงก์ you=ยู yes=เยส no=โน please=พลีส good=กู๊ด morning=มอร์นิ่ง night=ไนต์ happy=แฮปปี้ birthday=เบิร์ธเดย์ year=เยียร์
merry=เมอร์รี่ christmas=คริสต์มาส party=ปาร์ตี้ love=เลิฟ care=แคร์ welcome=เวลคัม the=เดอะ and=แอนด์ of=ออฟ it=อิต is=อิส it's=อิตส์ i'm=ไอม์ don't=โดนต์ let's=เล็ตส์ in=อิน on=ออน up=อัป to=ทู for=ฟอร์ by=บาย my=มาย me=มี we=วี
work=เวิร์ก from=ฟรอม home=โฮม condo=คอนโด house=เฮาส์ room=รูม lift=ลิฟต์ park=พาร์ก garden=การ์เดน tower=ทาวเวอร์ building=บิลดิ้ง
ai=เอไอ robot=โรบอต technology=เทคโนโลยี tech=เทค innovation=อินโนเวชัน science=ไซแอนซ์ lab=แล็บ test=เทสต์ testing=เทสติ้ง system=ซิสเต็ม network=เน็ตเวิร์ก security=ซีเคียวริตี้ hacker=แฮ็กเกอร์ virus=ไวรัส
token=โทเคน blockchain=บล็อกเชน crypto=คริปโต platform=แพลตฟอร์ม dashboard=แดชบอร์ด feedback=ฟีดแบ็ก feature=ฟีเจอร์ function=ฟังก์ชัน menu=เมนู option=ออปชัน mode=โหมด reset=รีเซ็ต restart=รีสตาร์ต
open=โอเพ่น close=โคลส start=สตาร์ต stop=สต็อป play=เพลย์ pause=พอส next=เน็กซ์ back=แบ็ก time=ไทม์ day=เดย์ week=วีก weekend=วีกเอนด์ today=ทูเดย์ black=แบล็ก friday=ฟรายเดย์ white=ไวต์ red=เรด blue=บลู green=กรีน
pink=พิงก์ gold=โกลด์ silver=ซิลเวอร์ one=วัน two=ทู three=ทรี world=เวิลด์ cup=คัพ league=ลีก premier=พรีเมียร์ champion=แชมเปียน champions=แชมเปียนส์ united=ยูไนเต็ด city=ซิตี้ liverpool=ลิเวอร์พูล
manchester=แมนเชสเตอร์ arsenal=อาร์เซนอล chelsea=เชลซี university=ยูนิเวอร์ซิตี้ school=สคูล teacher=ทีเชอร์ student=สติวเดนต์ book=บุ๊ก e-book=อีบุ๊ก ebook=อีบุ๊ก library=ไลบรารี
mister=มิสเตอร์ mr.=มิสเตอร์ mrs.=มิสซิส ms.=มิส dr.=ด็อกเตอร์ vs=เวอร์ซัส vs.=เวอร์ซัส etc.=เอตเซตรา nasa=นาซา unesco=ยูเนสโก unicef=ยูนิเซฟ opec=โอเปก asean=อาเซียน fifa=ฟีฟ่า gps=จีพีเอส ios=ไอโอเอส
java=จาวา javascript=จาวาสคริปต์ python=ไพทอน github=กิตฮับ api=เอพีไอ pdf=พีดีเอฟ qr=คิวอาร์ sim=ซิม pin=พิน vip=วีไอพี info=อินโฟ support=ซัปพอร์ต contact=คอนแทกต์ sms=เอสเอ็มเอส
go=โก off=ออฟ schedule=สเกดูล example=เอ็กแซมเปิล news=นิวส์ shirt=เชิ้ต ray=เรย์ best=เบสต์ big=บิ๊ก top=ท็อป sharp=ชาร์ป drive=ไดรฟ์ meet=มีต teams=ทีมส์ sheet=ชีต sheets=ชีต slide=สไลด์ slides=สไลด์ form=ฟอร์ม
icon=ไอคอน button=บัตตอน cookie=คุกกี้ browser=เบราว์เซอร์ search=เสิร์ช engine=เอนจิน hosting=โฮสติ้ง domain=โดเมน email=อีเมล inbox=อินบ็อกซ์ box=บ็อกซ์ set=เซ็ต setup=เซ็ตอัป setting=เซ็ตติ้ง settings=เซ็ตติ้ง
power=พาวเวอร์ bank=แบงก์ charger=ชาร์จเจอร์ charge=ชาร์จ adapter=อะแดปเตอร์ speaker=สปีกเกอร์ microphone=ไมโครโฟน headphone=เฮดโฟน watch=วอตช์ sport=สปอร์ต sports=สปอร์ต car=คาร์ sedan=ซีดาน hybrid=ไฮบริด
special=สเปเชียล event=อีเวนต์ sponsor=สปอนเซอร์ gift=กิฟต์ set=เซ็ต member=เมมเบอร์ point=พอยต์ points=พอยต์ bonus=โบนัส lucky=ลักกี้ zone=โซน level=เลเวล grade=เกรด final=ไฟนัล round=ราวนด์ round=ราวนด์ rank=แรงก์
skill=สกิล leader=ลีดเดอร์ senior=ซีเนียร์ junior=จูเนียร์ director=ไดเรกเตอร์ freelance=ฟรีแลนซ์ part=พาร์ต full=ฟูล interview=อินเทอร์วิว resume=เรซูเม่ job=จ็อบ holiday=ฮอลิเดย์ summer=ซัมเมอร์ season=ซีซั่น
beauty=บิวตี้ cream=ครีม serum=เซรั่ม spa=สปา makeup=เมกอัป jeans=ยีนส์ dress=เดรส sneaker=สนีกเกอร์ collection=คอลเลกชัน limited=ลิมิเต็ด edition=เอดิชัน original=ออริจินัล classic=คลาสสิก modern=โมเดิร์น vintage=วินเทจ
chicken=ชิกเก้น ice=ไอซ์ cream=ครีม chocolate=ช็อกโกแลต bakery=เบเกอรี่ restaurant=เรสเตอรองต์ bar=บาร์ pub=ผับ club=คลับ set=เซ็ต juice=จูซ soda=โซดา cheese=ชีส bacon=เบคอน sausage=ซอสเซจ sandwich=แซนด์วิช
"""
# Readings that the dictionary does not have or gets wrong. Syllables: onset, vowel (: long), final, tone (0 mid, 1 low, 2 falling, 3 high, 4 rising)
R = """
oppo=?Op1.po:2 whatsapp=wOt3.?Ep3 telegram=the:0.le:0.krEm0 netflix=net3.flik3 spotify=sa1.pO:0.ti1.fa:y0 firefox=fay0.fOk3 install=?in0.sa1.tO:n0 account=?Ek3.khaw0 enter=?en0.th@:2
podcast=phO:t2.khE:t3 influencer=?in0.flu:0.?en0.s@:2 player=phle:0.y@:2 presentation=phri:0.sen0.the:0.chan2 brand=brEn0 branding=brEn0.ding2 discount=dit3.khaw2 voucher=waw0.ch@:2 bank=bEng3 banking=bEng3.king2
customer=khat3.sa1.t@m0.m@:2 trainee=thre:n0.ni:0 train=thre:n0 training=thre:n0.ning2 trainer=thre:n0.n@:2 bangkok=bEng0.khOk3 coffee=khOp3.fi:2 bread=bre:t1 snack=sa1.nEk3 diet=day0.?et1 size=say3 lite=lay3
thank=thEng3 yes=ye:t3 please=phli:t3 night=nay3 birthday=b@:t2.de:0 it=?it3 it's=?it3 is=?it3 let's=let3 like=lay3 dashboard=dEt3.bO:t1 option=?Op3.chan2 close=khlo:t3 next=nek3 back=bEk3 black=blEk3
white=way3 pink=phing3 three=thri:0 champion=chEm0.pian2 champions=chEm0.pian2 student=sa1.tiw0.den2 github=kit3.hap3 contact=khOn0.thEk3 claude=khlO:t3 username=yu:0.s@:2.ne:m0 user=yu:0.s@:2 windows=win0.do:0
offline=?Op3.lay0 site=say3 internet=?in0.th@:0.net3 music=miw0.sik1 manager=mE:0.ne:0.c@:2 printer=phrin0.t@:2 monitor=mO:0.ni3.t@:2 center=sen0.t@:2 server=s@:p3.w@:2 folder=fo:n0.d@:2 creator=khri:0.?e:0.t@:2
scanner=sa1.kEn0.n@:2 designer=di:0.say0.n@:2 partner=pha:t2.n@:2 feature=fi:0.c@:2 super=su:0.p@:2 tower=thaw0.w@:2 powerpoint=phaw0.w@:2.phOy3 developer=di:0.we:n0.lOp3.p@:2 gamer=ke:m0.m@:2 silver=sin0.w@:2
mister=mit3.t@:2 dr.=dOk3.t@:2 teacher=thi:0.ch@:2 uber=?u:0.b@:2 error=?@:0.r@:2 youtuber=yu:0.thu:p2.b@:2 messenger=met3.sen0.c@:2 manchester=mEn0.che:t3.t@:2 hot=hOt3 lab=lEp3 feedback=fi:t3.bEk3 backup=bEk3.?ap3
up=?ap3 budget=bat3.cet1 double=dap3.b@n2 tiktok=tik3.tOk3 office=?Op3.fit3 follow=fOn0.lo:2 print=phrin3 i'm=?ay0 logout=lOk3.?aw3 check-out=chek3.?aw3 chatgpt=chEt3.ci:0.phi:0.thi:0 paste=phe:t3 test=the:t3
google=ku:0.k@n2 love=l@p3 sms=?e:s3.?em0.?e:s3 ios=?ay0.?o:0.?e:s3 macos=mEk3.?o:0.?e:s3 pdf=phi:0.di:0.?ep3 apps=?Ep3 app=?Ep3 mac=mEk3 macbook=mEk3.buk3 imac=?ay0.mEk3 data=da:0.ta:2 credit=khre:0.dit1
schedule=sa1.ke:0.du:n0 example=?ek3.sEm0.p@n2 news=niw3 shirt=ch@:t3 best=bet3 drive=dray3 meet=mi:t3 teams=thi:m0 form=fO:m0 button=bat3.tOn2 search=s@:t3 engine=?en0.cin2 hosting=ho:t3.ting2 inbox=?in0.bOk3 box=bOk3
setup=set3.?ap3 setting=set3.ting2 settings=set3.ting2 power=phaw0.w@:2 charger=cha:t3.c@:2 charge=cha:t3 adapter=?a1.dEp3.t@:2 speaker=sa1.pi:k3.k@:2 headphone=het3.fo:n0 watch=wOt3 special=sa1.pe:0.chian2 event=?i:0.wen3
gift=kip3 member=mem0.b@:2 point=phOy3 points=phOy3 final=fay0.nan2 round=raw0 rank=rEng3 leader=li:t3.d@:2 senior=si:0.nia2 junior=cu:0.nia2 director=day0.rek3.t@:2 part=pha:t3 interview=?in0.th@:0.wiw0 job=cOp3
makeup=me:k3.?ap3 dress=dre:t1 sneaker=sa1.ni:k3.k@:2 edition=?e:0.di1.chan2 vintage=win0.the:t3 chicken=chik3.ken2 ice=?ay3 juice=cu:t3 sausage=sOt3.se:t3 sandwich=sEn0.wit3 collection=khOn0.lek3.chan2 original=?O:0.ri0.ci0.nan2
bakery=be:0.k@:0.ri:2 restaurant=re:t3.t@:0.rOng0 sharp=cha:p3 limited=li0.mit3.tet3 browser=braw0.s@:2 skill=sa1.kin0 spa=sa1.pa:0 special=sa1.pe:0.chian2 ray=re:0 off=?Op3
"""
LETTERS = dict(zip("ABCDEFGHIJKLMNOPQRSTUVWXYZ", "เอ บี ซี ดี อี เอฟ จี เอช ไอ เจ เค แอล เอ็ม เอ็น โอ พี คิว อาร์ เอส ที ยู วี ดับเบิลยู เอ็กซ์ วาย แซด".split()))
LETTER_R = "?e:0 bi:0 si:0 di:0 ?i:0 ?ep3 ci:0 ?et3 ?ay0 ce:0 khe:0 ?En0 ?em0 ?en0 ?o:0 phi:0 khiw0 ?a:0 ?e:s3 thi:0 yu:0 wi:0 dap3.b@n0.yu:0 ?ek3 wa:y0 sEt3".split()
UNITS = {"km": "กิโลเมตร", "kg": "กิโลกรัม", "g": "กรัม", "mg": "มิลลิกรัม", "ml": "มิลลิลิตร", "cm": "เซนติเมตร", "mm": "มิลลิเมตร", "m": "เมตร", "KB": "เคบี", "MB": "เอ็มบี", "GB": "จีบี",
         "TB": "ทีบี", "Mbps": "เมกะบิตต่อวินาที", "Hz": "เฮิรตซ์", "kHz": "กิโลเฮิรตซ์", "MHz": "เมกะเฮิรตซ์", "GHz": "กิกะเฮิรตซ์", "W": "วัตต์", "kW": "กิโลวัตต์", "V": "โวลต์", "mAh": "มิลลิแอมป์", "km/h": "กิโลเมตรต่อชั่วโมง"}
TONE = ["˧", "˨˩", "˥˩", "˦˥", "˩˩˦"]


def ipa(code):
    out = []
    for y in code.split("."):
        t, y = TONE[int(y[-1])], y[:-1]
        y = re.sub("[ptk]$", lambda m: m[0] + "̚", y)
        for a, b in (("ng", "ŋ"), ("ch", "t͡ɕʰ"), ("c", "t͡ɕ"), ("ph", "pʰ"), ("th", "tʰ"), ("kh", "kʰ"), ("E", "ɛ"), ("O", "ɔ"), ("@", "ɤ"), ("?", "ʔ"), ("ia", "ia̯"), ("y", "j"), (":", "ː")):
            y = y.replace(a, b)
        out.append(y + t)
    return "/" + ".".join(out) + "/"


if __name__ == "__main__":
    here = os.path.dirname(os.path.abspath(__file__))
    sys.path.insert(0, os.path.dirname(here))
    from rangsiman_g2p import g2p
    from th_fix import Fix
    F = Fix(g2p(), json.load(open(here + "/th_pron.json", encoding="utf-8")), {})
    T, C = dict(p.split("=") for p in W.split()), dict(p.split("=") for p in R.split())
    assert not set(C) - set(T), set(C) - set(T)
    P = {}
    for e, t in T.items():
        if e in C:
            P[t] = ipa(C[e])
    for e, t in T.items():
        if t not in P and not (F.known(t) and F.segment(t) == [t]):  # not one dictionary word: join its parts
            P[t] = "/" + ".".join(F.pron(x).strip("/") for x in F.segment(t)) + "/"
    P.update(zip(LETTERS.values(), map(ipa, LETTER_R)))
    EN = {k.replace("-", ""): v for k, v in T.items()}
    json.dump(dict(EN=EN, LETTERS=LETTERS, UNITS=UNITS, PRON=P), open(here + "/th_en.json", "w", encoding="utf-8"), ensure_ascii=False, separators=(",", ":"))
    print(len(EN), "words,", len(P), "readings")
