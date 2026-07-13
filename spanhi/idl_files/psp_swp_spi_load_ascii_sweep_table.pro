PRO psp_swp_spi_load_ascii_sweep_table, emode, tbl

   ;; Find file
   emode_str = strcompress(string(emode,format='(I2)'),/remove_all)
   dir = '/Users/rlivi/programs/sweapsoft/idl/rl/projects/psp/sweap/spi/sweep_tables/'
   filename = dir+'/psp_swp_spi_sweep_table_'+emode_str+'.txt'
   
   ;; Open File
   openr, lun, filename, /get_lun
   array = []
   line = ''

   ;; Read File
   WHILE NOT eof(lun) DO BEGIN
      readf, lun, line
      array = [array,line]
   ENDWHILE
   free_lun, lun

   ;; Find Comments
   pc = where(strmid(array,0,1) EQ '#',cc)

   ;; Find Data
   pc = where(strmid(array,0,1) NE '#',cc)
   data = array[pc]
   
   ;; Parse Information
   dacs = lonarr(4,4096)
   FOR i=0, cc-1 DO dacs[*,i] = strsplit(data[i],' ', /extract)
   hem_dacs  = reform(dacs[0,*])
   def1_dacs = reform(dacs[1,*])
   def2_dacs = reform(dacs[2,*])
   spl_dacs  = reform(dacs[3,*])
   
   ;; !!!!!!! Kludgy way to get constants
   ;; TODO: GET VALUES FROM # COMMENTS
   ratios = [1.,.3,.1,.1,.001]
   emin = 20.
   emax = 30000.
   tmp = spp_swp_spanx_sweep_tables([emin,emax],spfac=ratios[2], emode=0, _extra = spani_params,/new_defl)
   nan = !VALUES.F_NAN
   
   tbl = { $
         EMODE:emode,$
         SENSOR:0,$
         HEM_DAC: hem_dacs,$
         DEF1_DAC:def1_dacs,$
         DEF2_DAC:def2_dacs,$
         SPL_DAC: spl_dacs,$
         FSINDEX: tmp.fsindex,$
         TSINDEX: tmp.tsindex,$
         TIMESORT:tmp.timesort,$
         DEFLSORT:tmp.deflsort,$
         SWEEP_PARAMS:{ $
           EMIN:     nan,$
           EMAX:     nan,$
           K:        nan,$
           RMAX:tmp.sweep_params.nen,$
           VMAX:     nan,$
           NEN:tmp.sweep_params.nen,$ 
           SPFAC:    nan,$
           MAXSPEN:  nan,$
           HVGAIN:   nan,$
           SPGAIN:   nan,$
           FIXGAIN:  nan,$
           VALID:1}}

END

