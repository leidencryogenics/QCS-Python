from QCS import QCSv1

with QCSv1() as src:
    src.initialize_outputs()

    src.zero_all()
    src.set_current(1, 25, unit="uA")      # CH1, 25 µA
    #src.set_current(2, 25, unit="mA")      # CH2, 25 mA 
    src.set_current(2, 35000)               # CH2, 35 mA 

    err2 = src.read_error(2)
    print(err2.error, err2.error_bit)

    #print(src.read_errors())
  