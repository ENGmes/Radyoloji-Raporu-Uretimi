"""Rapor metni temizleme fonksiyonları.

clean_report_iu(), literatürle karşılaştırılabilirlik için R2Gen (Chen et al., 2020)
ve R2GenGPT (Wang et al., 2023, BSD-3-Clause) depolarındaki IU X-Ray temizleme
fonksiyonunun birebir aynısıdır. Bu fonksiyonu DEĞİŞTİRME: değiştirirsek metrik
skorlarımız literatürdeki skorlarla karşılaştırılamaz hale gelir.
"""
import re


def clean_report_iu(report: str) -> str:
    """IU X-Ray raporunu R2Gen tarzında temizler.

    Yaptıkları:
      1. Tekrarlanan noktaları ve "1. 2. 3." gibi madde numaralarını kaldırır
      2. Küçük harfe çevirir ve cümlelere böler ('. ' üzerinden)
      3. Her cümleden noktalama/özel karakterleri siler
      4. Cümleleri ' . ' ile birleştirir -> nokta ayrı bir "kelime" olur

    Örnek:
      "Heart size normal. No effusion."  ->  "heart size normal . no effusion ."

    Not: 'XXXX' belirteci SİLİNMEZ, 'xxxx' olarak kalır (literatür de böyle yapıyor).
    """
    report_cleaner = lambda t: (
        t.replace('..', '.').replace('..', '.').replace('..', '.').replace('1. ', '')
        .replace('. 2. ', '. ').replace('. 3. ', '. ').replace('. 4. ', '. ').replace('. 5. ', '. ')
        .replace(' 2. ', '. ').replace(' 3. ', '. ').replace(' 4. ', '. ').replace(' 5. ', '. ')
        .strip().lower().split('. ')
    )
    sent_cleaner = lambda t: re.sub(
        r'[.,?;*!%^&_+():-\[\]{}]', '',
        t.replace('"', '').replace('/', '').replace('\\', '').replace("'", '').strip().lower(),
    )
    tokens = [sent_cleaner(sent) for sent in report_cleaner(report) if sent_cleaner(sent) != []]
    return ' . '.join(tokens) + ' .'


def for_display(clean_report: str) -> str:
    """Temizlenmiş raporu kullanıcıya gösterilecek hale getirir (sadece arayüz için).

    'xxxx' belirteçlerini kaldırır, cümle başlarını büyük harf yapar.
    Metrik hesaplamada KULLANILMAZ.
    """
    sentences = [s.strip() for s in clean_report.split(' . ')]
    out = []
    for s in sentences:
        s = re.sub(r'\bxxxx\b', '', s.rstrip(' .'))
        s = re.sub(r'\s+', ' ', s).strip()
        if s:
            out.append(s[0].upper() + s[1:] + '.')
    return ' '.join(out)
