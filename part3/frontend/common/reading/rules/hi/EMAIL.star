# EMAIL: handles are never read in Hindi; the router sends them to English.
reader("upi", cases = [case(value = 'fail("UPI IDs are read in English")')])
