PRO spp_swp_spi_merge_p2x, data_p2x, sf=sf, st=st, af=af, at=at

   ;;GOTO, skipp
   ;;syear = '22'
   ;;smonth = '09'
   ;;ddd = 3
   ;;sday = string(ddd,format='(I02)')
   ;;datte = syear+'-'+smonth+'-'+sday
   ;;timespan, syear+'-'+smonth+'-'+sday, 10
   ;;skipp:
   
   ;; --- Load All Data ---
   
   ;; Load SPAN-I Calibration Values
   COMMON spi_param, par, dict
   spp_swp_spi_flight_par

   ;; Select Data Type
   IF keyword_set(sf) THEN ttype = ['sf20','sf21','sf22','sf23']
   IF keyword_set(st) THEN ttype = ['st20','st21','st22','st23']
   IF keyword_set(af) THEN ttype = ['af20','af21','af22','af23']
   IF keyword_set(at) THEN ttype = ['at20','at21','at22','at23']   

   ;; Load Level1 data
   spp_swp_spi_load, type=ttype, level='L1', /save

   
   
   ;; --- Extract Data and Get pointers ---

   ;; Archive Full
   IF isa(spp_data_product_hash('spi_af20_L1')) THEN dat20 = (spp_data_product_hash('spi_af20_L1')).data
   IF isa(spp_data_product_hash('spi_af21_L1')) THEN dat21 = (spp_data_product_hash('spi_af21_L1')).data
   IF isa(spp_data_product_hash('spi_af22_L1')) THEN dat22 = (spp_data_product_hash('spi_af22_L1')).data
   IF isa(spp_data_product_hash('spi_af23_L1')) THEN dat23 = (spp_data_product_hash('spi_af23_L1')).data

   ;; Archive Targeted
   IF isa(spp_data_product_hash('spi_at20_L1')) THEN dat20 = (spp_data_product_hash('spi_at20_L1')).data
   IF isa(spp_data_product_hash('spi_at21_L1')) THEN dat21 = (spp_data_product_hash('spi_at21_L1')).data
   IF isa(spp_data_product_hash('spi_at22_L1')) THEN dat22 = (spp_data_product_hash('spi_at22_L1')).data
   IF isa(spp_data_product_hash('spi_at23_L1')) THEN dat23 = (spp_data_product_hash('spi_at23_L1')).data
   
   ;; Survey Full
   IF isa(spp_data_product_hash('spi_sf20_L1')) THEN dat20 = (spp_data_product_hash('spi_sf20_L1')).data
   IF isa(spp_data_product_hash('spi_sf21_L1')) THEN dat21 = (spp_data_product_hash('spi_sf21_L1')).data
   IF isa(spp_data_product_hash('spi_sf22_L1')) THEN dat22 = (spp_data_product_hash('spi_sf22_L1')).data
   IF isa(spp_data_product_hash('spi_sf23_L1')) THEN dat23 = (spp_data_product_hash('spi_sf23_L1')).data

   ;; Survey Targeted
   IF isa(spp_data_product_hash('spi_st20_L1')) THEN dat20 = (spp_data_product_hash('spi_st20_L1')).data
   IF isa(spp_data_product_hash('spi_st21_L1')) THEN dat21 = (spp_data_product_hash('spi_st21_L1')).data
   IF isa(spp_data_product_hash('spi_st22_L1')) THEN dat22 = (spp_data_product_hash('spi_st22_L1')).data
   IF isa(spp_data_product_hash('spi_st23_L1')) THEN dat23 = (spp_data_product_hash('spi_st23_L1')).data
   
   ;; --- Combine All Products (20+21+22+23) ---

   IF isa(dat20) AND isa(dat21) AND isa(dat22) AND isa(dat23) THEN BEGIN

      ;; Times of products
      t0 = dat20.time
      t1 = dat21.time
      t2 = dat22.time
      t3 = dat23.time

      ;; Number of Samples
      n0 = n_elements(t0)
      n1 = n_elements(t1)
      n2 = n_elements(t2)
      n3 = n_elements(t3)
      
      ;; Select Sample
      nn = n0
      samp = t0

      ;; Packet Accumulation
      acc20 = transpose(rebin(dat20.NUM_ACCUM, n0, 512))
      acc21 = transpose(rebin(dat21.NUM_ACCUM, n1, 512))
      acc22 = transpose(rebin(dat22.NUM_ACCUM, n2, 512))
      acc23 = transpose(rebin(dat23.NUM_ACCUM, n3, 512))

      ;; Convert raw counts to rates
      dT = 0.218D / 256.D
      r0 = dat20.DATA / acc20 / dT
      r1 = dat21.DATA / acc21 / dT
      r2 = dat22.DATA / acc22 / dT
      r3 = dat23.DATA / acc23 / dT

      ;; Sample to packet with highest data rate (dat20)
      d0 = r0[*,value_locate(t0, samp)]      
      d1 = r1[*,value_locate(t1, samp)]
      d2 = r2[*,value_locate(t2, samp)]
      d3 = r3[*,value_locate(t3, samp)]
      
      ;; Combine all data products
      dd0 = reform(d0,32,16,nn)
      dd1 = reform(d1,32,16,nn)
      dd2 = reform(d2,32,16,nn)
      dd3 = reform(d3,32,16,nn)
      rates = [[dd0],[dd1],[dd2],[dd3]]      

      ;; Transpose to make time first index
      rates = transpose(rates,[2,0,1])



      ;; --- Create Level 3 Data ---

      ;; Find and Load Energy Table
      ;; TODO: Right now, we assume that the same table is used
      ;; throughout the encounter (nrg_id[0]). Fix later to make
      ;; it flexible to table changes.
      nrg_id = ishft(dat23.mode2,-4) AND 'F'x
      psp_swp_spi_load_ascii_sweep_table, nrg_id[0], table 

      ;; Mass Table
      ;; mass_mode << 14
      mas_id = (ishft(dat23.mode2,-14) AND '1'x)[0]
      
      ;; Derive Energies
      e4096 = 1.*table.hem_dac / 'ffff'x *4. * 1000. * 16.7

      ;; Derive Full-Index Energies
      e32 = reform(e4096[table.fsindex],4*256)
      e32 = e32[indgen(32)*32]

      ;; Adjust energy array to match mlut dimensions
      e32 = rebin(e32, 32, 64)
      
      ;; Derive Full Index HEM DACs and keep 7 MSB
      ;; These will be the indeces for the MLUT table
      d32 = reform(table.hem_dac[table.fsindex],4*256)
      d32 = ishft(d32[indgen(32)*32],-9)

      ;; Double Check the energy indexes
      ;;aaval = value_locate((par.sci.ev-15000.),reform(e32[*,0]))

      ;; Get Mass LUT
      IF mas_id EQ 1 THEN mlut = par.mas.mt[*,d32] $
      ELSE mlut = par.mas.mt_old[*,d32]

      ;; Get TOF Table
      tof_lut = par.mas.mt_tof[d32,*]
      
      ;; Get Mass Binning Factor
      IF mas_id EQ 1 THEN bin_fac = par.mas.mt_bin[d32,*] $
      ELSE bin_fac = par.mas.mt_bin_old[d32,*]
      bin_fac = transpose(rebin(bin_fac,32,64,nn),[2,0,1])
      
      ;; Get Gemoetric Factor [cm2 sr eV/eV]
      ;; Includes grid and MCP efficiency.
      geom_1125 = 0.000023D
      geom_2250 = 0.000046D
      geo_fac = 10.*geom_1125 + 6*geom_2250

      ;; Get deltaT Factor
      tim_fac = 0.218 / 256.
      
      ;; Derive Time-of-Flight table
      tof_lut = fltarr(64,32)
      FOR i=0, 63 DO FOR j=0,31 DO tof_lut[i,j] = mean(tof[where(mlut[*,j] EQ i),j])

      ;; Transpose Mass LUT to match data
      tof_lut = transpose(tof_lut)

      ;; Store all data into structure
      data_p2x = {rates:rates,$
                  time:samp,$
                  acc20:acc20,$
                  acc21:acc21,$
                  acc22:acc22,$
                  acc23:acc23,$
                  tof_lut:tof_lut,$
                  e32:e32,$
                  tof_eff:0.2,$
                  geo_fac:geo_fac,$
                  bin_fac:bin_fac,$
                  tim_fac:tim_fac,$
                  nrg_id:nrg_id[0],$
                  mas_id:mas_id[0]}


      ;; --- Store Raw data into TPLOT ---
      ttplot = 0
      IF ttplot THEN BEGIN 

         ;; Get Spice Coordinates
         ;;spp_swp_spice, /pos;;, /quat
         
         ;; Convert Rates to DEF
         ;;    Rates = Counts / dT / Packet_Accumulation
         ;;    DEF = Rates / Geometric Factor / Mass_Binning / TOF_Efficiency
         data = data_p2x.rates / data_p2x.bin_fac / data_p2x.geo_fac / data_p2x.tof_eff
         
         ;; Generate EFLUX vs ENERGY Spectrogram
         x = samp
         y = total(data,3)
         v = reform(e32[*,0])
         store_data, 'SF2X_EFLUX_vs_ENERGY_eV', data={x:x, y:y, v:v}

         ;; Generate EFLUX vs MASS Spectrogram
         x = samp
         y = total(data,2)
         v = mean(data_p2x.tof_lut,dim=1)         
         store_data, 'SF2X_EFLUX_vs_MASS_tof', data={x:x, y:y, v:v}

         options, ['SF2X_EFLUX_vs_MASS_tof',$
                   'SF2X_EFLUX_vs_ENERGY_eV'], spec=1, /no_interp, ystyle=1

      ENDIF

   ENDIF

END
