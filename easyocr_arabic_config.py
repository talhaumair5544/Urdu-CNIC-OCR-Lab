"""Original EasyOCR Arabic/Urdu generation1 trained character ordering.
Source: https://github.com/JaidedAI/EasyOCR/blob/master/easyocr/config.py
Model weight URL & MD5 come directly from the upstream config.
Licensed Apache-2.0; see third_party_licenses/EASYOCR_APACHE2.txt.
"""
CHARACTERS = '0123456789!"#$%&\'()*+,-./:;<=>?@[\\]^_`{|}~ abcdefghijklmnopqrstuvwxyzABCDEFGHIJKLMNOPQRSTUVWXYZ٠١٢٣٤٥٦٧٨٩«»؟،؛ءآأؤإئااًبةتثجحخدذرزسشصضطظعغفقكلمنهوىيًٌٍَُِّْٰٓٔٱٹپچڈڑژکڭگںھۀہۂۃۆۇۈۋیېےۓە'
WEIGHTS_URL = "https://github.com/JaidedAI/EasyOCR/releases/download/pre-v1.1.6/arabic.zip"
WEIGHTS_MD5 = "993074555550e4e06a6077d55ff0449a"
WEIGHTS_FILE = "arabic.pth"
