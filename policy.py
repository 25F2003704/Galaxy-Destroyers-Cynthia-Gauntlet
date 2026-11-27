"""Standalone sandbox-compatible Phase 7 battle policy."""
import base64,math,zlib
POLICY="P2"
P={"threat_mode":"mean","agg_mix":0.7,"risk_aversion":0.1,"ko_opp_reward":1.8,"ko_own_penalty":1.35,"opp_hp_weight":1.0,"own_hp_weight":0.85,"tempo_weight":0.14,"priority_weight":0.12,"drain_weight":0.45,"recoil_weight":0.65,"pp_low_penalty":0.04,"counter_preserve_weight":0.22,"endgame_weight":0.18,"switch_cost":0.12,"switch_gain_margin":0.18,"sacrifice_bonus":0.2,"switch_hysteresis":0.28}
_TC_S,_PK_S,_MV_S=zlib.decompress(base64.b85decode("c-n1y>yoQF&-DNIUQ&h4A&^|mDgy>H0nBhnhFtyEEt8pKKi^KVtCj>lO0AaciIk2K7o{%BTy%C(uA|CDwT>F6lv9aQXRT_j8mIAJ<6`aN*u|NSa~Bs;>~s>jMCl}R$vH}lPD-6rE~#B&b<*fG(y4Z7>e5`NMyJ-L5IUDdI*VPF=q%Tnby?%i%AL>pTt??wpBtA)F4rzkU7oo-cX^@n%H>w)P&r*hu84J!>LQDZ+!d8BtS%aDv^J?TnKrpLg*L{S#u?|zb5vSaHm*9mD%Vxvs>)T?RZUc@s7`cU>AH4x<7}jD;%usIrfuP@(YA3-?3&ayMmJVB_@{GDJBNwo&K25O{KNg9Dg9uU(LXM^N%}a^Bc30f7gtlx=2HLDi%Oy=mMo5S0^#EOi~1Kol1%4%<da{GoqcVpb?+}WOG><4Q;}q7rEO<FUK*RIct~#$=V~`s(@lQ3l>g#EcRE&H$NDF|n%>;Z(+ub~9@MT@?8{I5KnMM5=FVJnhHkr9<8gX{d?=5Gk}R$?7FyeQrhIZ{_RA&ym-HCr7|-}9#&AYIcdNVDD6Zl&y6|e(BYK`of4fxw;u(|Y@Mpc8A+5~VjrNkF84PtnA4`13@G+Pg%|{ich0(~gd<OYo`r4!UB!i}cW>G7;4QqfwcX5S2y|P%#=Qg0BzQ4GC$sOZZ!jn-Wa;y)m8E=Q@TACK^=znN<WQWSCJ%O}e{eCHGOvuY(Vo50;?Yi2_`Coj;v}%3VrLJ?xF;`Q$3yjgJhnm%<CY{GnENka$^k5r&5T&`gCsx@4n!UHSx#V0QqZc%^=sdfY)@*Cn^!p{spy|{eYs{gh#?~^0sEQw$lvgW08L8;&ZMZZTEcSd+Uzi8h0^;5;3$`-HR^rv4SYxI3Tr|rx`)$4C6&7&BCmkm4@ll7lSS*u+3&Up7V6MN=M^}5_aP_{`imt!#H2PZhn4s?#%k?(;j#d0YgWralXLqyXB~4(x4{Q?6a-pJI7Q3S<xa<~fu<26Ako$4LtnELVVSJ7@wMH8Tgwc4;A&F<11<XQsm;<)|>BpAS-eVOndX5+6ibF9|?p3aLdCq8PtL=mHJ!7U{SW@gLHfZafmezvd)nVoI4`1%Fb!MCSL8X4w4>r4o^FT9NGw;FAtXkBf6Z%=X%>(xAADYK|^4zdK8_Z>HW@}|TA%r>N*JanrRA`C&@AMB0?1!tGQoL?6{3C~T!T@qU09hyoJ8#o^NsHhHvT>e@dF<|VDeQ9!%?<8zQ=4e+W_0G_@Bz#S=*B03VyQfgGNLnl!M+PsL{CNe+W1+VUtxic-x&%_W9lrwsAT;T{8oJ7%y{gkil%5%UuY2~2Kn4Q&0Js7EGhIuf5$ycqcWly%vjqQ5P<j*shRjC!=lRe79)dd(v{|h*LumQTK#${v*gTuh!gc4#~7Eh^W2GrE82yA>Tms%i+n3Pu5N|FuJAC0p+Vl=h*l<Ou&eT{?7JJ-KYK29hHd3j1cj}fCxAX^Ht;eGihXw@<lDu?Nu~xhzz`DM$QNVV<KZV<EliHci|%`%sGY^$G^Y2X2P}S@QnA;F0sx#@cD94dj0NPjF=cPLA>WuD*HG&`4~kCgFj3fu2WAiZO+?X{0CR<^F!eZkYKZ;5U=J_OAZnixHGZJ#(1RaJu}%oA`sRavM7%A*e+9tvfCktJKTob(9OppX;?%yRXFns5!PqQ31F;7i_oDzE)okjHo}DL7uW^CrOU(u4V@Je?%kP*3q1WmxrQ%VWZCq)$8y13dj>QLNZ`y4{R7v7S7x0>b(I%myH0!0xk{0hSM4BWs6jy#U503RAj&}ymW*E~3xUrXltF#m2ISDkgkG1*Uy8eGmv$j2aU=8a{EZ~6X#!z%+2Rk>6mN6C;<^)WG;?WYH95?{SBZdRus=KyF5JBH;1bYPYjL$LT>*~304FbsVgVY1_AqIE|fCByEDyMi8spdX%{iRDkB1VsB8lm+OKLRr-uJz0y2XkSZTi}fK%ddl`Lr4P+7!relR1C-^HB$#itO!FIeS>_&XK8Eg#*Qt4J`vFPL*H}P0NRJkIm-$Jp(Q3yTnbV21e<e~^mrF@fMazj6#nsq>A^{6Om<b^6Y3i+ZSBfA7xa;Zt<xK@(%ZO9pbz2<cbS1;GG?(Yu<vPMT*excM!_SCoQm7%F>fd^F9e!8DM=ov*bqw3|A?XJ*WxMIH^SKuBkas>8GIRft-V_tAU~!jbLWz)y#f13a5Sd`W7Lc&z^`gG<@S7nDPa%pI>n$674x71RL_<qDvO`G5f#{vsAdFAespGt#ne14FKB!%8W|N0IccT2TUS$D=~DF^6g>NChsg_ux(2*^kE3{u!5z`ZGEqz%Bbmei&hb!O?T>BSYJ&~rKp%997|Q`9L9?w0rg@!wbEsnbF~6C5zt!A{CrE6`M`K8hnH#%SuBL5%iI;$a>pZ<Sh?-!;5I?x4y3j>joguaewD3<oA^;_z17t7|&!+EMv(6+IEg-7`eY}%cG~GDL?Eb|qz&pWHfT>@b-k7G@xw1-}Q>KwpJ|7W92sS6J>jH9b))4#I0TBz^JyWrh5*El{=nDMB6~um??K;~96t%(H>7)%56|)8{1`%2==8V3V!`lZaHh#lZYPHt_#<4zMTT_b574eg6fjy1&mO<S22K!tm@iTx7kQW}*!swkJCVY^_+%@5H7F!OQ(MGw_dWgH^4iw!Y5OaP|+dJ(Zd;MfXLM5cBWd#(UD?&4j9>Ec|B;r|Usw>hA>)aw^+0>XPKkBA>SXHZCGNetMMJ_^D*Vc~c1q}%ehAjadU`wq9FkuR|;3y^dS(TuJjzJ6)p5RpEk1IXB?Pddu>Do(K%fi)S8i?Q20A|byJlxK<zMORidx7on!ID{3Cq-gZpQcfTFn5c;<0@6xwl@`b+tA4Kc#!3)k(wbnEs{3bk#%-a4*VFkNm9PwgVvaTNg1}9zntR1(p+I=aQScidh)`SMmb-KjNw_h6NY=H7=(&)_Q!x6z_Jb0H7rtxkT^1<X?=eLt4xfg#>+aVxVBadyV4CTizKy7M7~uw+G(jb{T=qdpxh2vX_zUdsktgETbXUSFH4}b4|vWurW!$ka9eJY0WmsAo|(%Rv$+FGW^UR5?;uNE8Ms?8D~Kyun~>KLBawWry^zf;R+tkzzVU5;-$l+`6)OM&5T8Z<=#d{X<6{UT?ZCtU3GKWMQ%9CWQ0C?{AH;yRe(FZ{s}O+012k%PGfRf(vg8})LT+5?)m)vK@V<oRJ2@!$4h%$JNkMlrm`n06i)jwPww&bDkz81@-b#qsOytb2AdLo;fgX;e1zj*UoVnJnn<hW`6;M^srEdBgjPF~uNl-oLJH@{=j(xo87WDhhkJiDDWXKo+Hp1x{9CXk?jG#gS7&H%Ir-OdJG^?M2=8RxK4TytdTQ`EJ%91-q$D&K5ztEBQD<7c=;&M0O;vPeRm6<L%&`L5kQvDqZ1Ez-51EBjOnQf;ExG==qSkqutN_;~DOwZ57p+GXEm|ieNS^_I_SVz-^^eJwo93-~p_Gu(x2JDgh^jP2~zjkfg@8#AsVuH#7@I4D5`iiV}8<<5#<k)wZ6e|or*|i%H2}Uznrjcj(;+H%(bM5Z?D?elY9K09#^Oy88g<etvOJ<%@s3g9Ad4LJ_DLw)qt)2ChFPLG^5Asa>sADW3e1GlZ&&AZF{n&(=n~`5{i0vS17FnAn$sy&7(?bjnVjbR`rC!q!a&M+S%0ApmU@miEmqC8pMnkGmVR$=JFsLC0ur4<m4aOhQ*%^`v5I0*%Tn8x4p+bU@`SbOLR0Fi^;<SWx`RN}ca{4uQC!uAKN{wizoBK`%lnQes4TZ7XeA6&#sYs$&OCSqCMtYk~S?*#j*kLUL1>w8RU3Ife%CKn(WYh7yG)R=8N{~3HCwh32NcAA0p=>iVfC_oU40<y%=|v`m#3aMd;|GiB%`}r8m~`T5lPZzOAfn%q!wF(JEiQ~_O0K;%4Oa*l^bk<YIgtYLy2FAZ1s?=eV^}t<3*x;r6rW)wR;UjcT#w;*{2w7DO{Ld`m8~MEFtb)n7<MAnI%UyT2XCH`<itN}(i1qzQ-O>j4fM=3@OptA!^#ET(<8qE4RrajEjd9Euls2m1<GJ19!wos51C^R=&AYkS=^gQ41gmAV{k;{jYdwzM?KKWhRh!fI%!xTgt;-N)J0SQE)*F8n1hWO)ST9e@7G=BdyftP^&MYkfdSpZD-W`jMA~6Q4umqMVnjZUdD&Xn7R}{{2}Qr%Ys5lH4lzVl&gvLJqu+iopje85U~D-bcKkCNp=>M>!NCCP$VmqS&>V<>NuPugzz<m`<^D#@6lx}6M6Fqn%j-%4)mKPJ2h+lCQz`AKUflYgQi|1S{Ux=M{7GKO9fYF0nRyCibYtGE5|U9UhEN!IV1%jExY9zzeqKc*G=r;s)^|hAXa`a}WT~vjG4+dCWf09u3~FGx<f0F*cODc^u4vq_^ul5n^9nY0+Z-zvm|jfq6;mxV6oX$LtoxWEO%E=Sv&1%-QL>3DkYU)UbmrL2c(Xf03vuO3N+TVIHLh&PWkeLop4%|0aouksXCAl<;_O_*nZ_Qor0gYCSy^5AE4?bdEsy6w5wy&WkrO18RcKal&y+82C9!oyLMG7#H{ez*-y4E)N1v6-4l50t&iT;;o_1-ZY$og@mM`GpG@46NOTkS1l7%BGR&GU7OSB7x@f?G-tr@#bYDeHz*i}|90oWvdtD_5^CAIcU5V1yfHLZ|?21z7-#9E+mDVk7-oWbNO$zb-gh$ml%B3lxQY}mQ$(6w&eEwEqx`zv+Rd4>*t-qCrIZ%AfjtO^7t`O#K8Wzz=aJ5Nbstsc^x@1y5iC=M;?#j_Sp`Cw09WdAVyf?G^e!W6o38$%i?HF_c&R;XKmBIdqH{yfWIxUxSS&_b_x(~!o*4vXX^GJBSXkd^^h_|O+YMY=(@EzaOxc(g@J^NFJhQIK3ucsz!>)whl=$C_8DC6Mb48&3{WGMtew6MKgZ{HHfR1m#W2rC$F;6S~~ygBA(8eDjIp><Wn5E_Ehn5^Ery$(1Fin}oR{sgUI`u#BX5RKVy!z@h13Y){Iy4;ql?Q^U|WfSyEh+%Uzznt_^Hry}<ZrlLUtBP<ry+ek`^gyT?nezAZ@rlP2+7%NbPOH^o5QXPPvEdeo1Zx_N$0tg=U%3=n`HGY9AFn)m_gi=fj_BHxy1?Oh5^e(~0$6{WiU+ly*)spzFB;D)=3$+c%gVTar{PJe3)b?aNl|nRD&j<dTUeP+d+|Hx~a016f2zG`{!q+tmgHkfzB{<eRi12`s9Uf@O9y}}2a0U<yo{~uv=ec1nDQZWU_ha|N(2gmk5f))(ooxcfcXPLF!G2{wv2tf>$PuDkJW1G?D&imo3Q{pk%9IC~pKK4tPFf_Ch-l6n><q=cbV9oXl=F~)Lk=!B?NU?=2|s_ybpqaSFia8<DZb?J0MZ&cuoS8-PiG{WB48f!Rf={SE2*+GSOwAS6rYcil`jplIw2N?4rIA3{emzw0V7_hp9o@wDj&N5>U)73=2C1Zdh&yD>1JWpa&AC=3v)+a&~M^+H&8PLzLLnS`fcf7r6xKU6Im>pM+)abHQej)PZ&ZWiic_0PB{8I&{E{sus)PtYbg`&u?|f=klnkBOOjs5m7G4ZEtrX6oOL0s<TUt!uiSx`!F0qmzBDwmlxk$h^1lT8ke{BR@`AVsgvXFgn(+ua{sw|7l_HHQBA2xB^!h>{A7FNlR1;%j4$S-`Vf1$ashI{qF}_yt4t#F)sy!poH2cyAH{+3C%=JpX6>wx)_9KyJ;-(&<@`JV7ri0DG4<1qw=+qM}ZS#g)hGWveqYA%sjO6iqGws46BEsgkKsA^5>wIP9+T6|m9G-k5WHwT=uY|&kf;qr<MA*Z|<Sdu<R>qIn^y|XtahI4Cf*_;=oGKLTlLfpumkA(&VyU<`XkRE&6)KdB5-j5I=qQv<S1G1<alww))vP?G&@AD7G5688_&UQmE07Kh)xx@w(1c<u#$-XZOjn1a6CTyclU!%FOY&{gC?S1e@dAqkG16Sh<-j}e<|3sWj^43YV^fo~lJS8Qm@9<+7N}7dPB=*u5b-UuB{?Vs+Z2yOCPVqmYMmsYJRMfdj*0|~2%!D|-QSZv?vgA?k>sxU095A!&H&P>Cv-CL0Bhmt&TcR2ETL`;o{~Y%3e;FhVg8#1m~d8JLNnHjo9#nRFBqdj?veye&wVK5>>jadr5okfrLxo7g`$m;!i?i300TwGv(gBhQ%?I?HLVMX_tgO+C5jKsio$*_)<~i$r=?PxSZPKOOGssf3L%xJBMYm+kRxHe7$?Zt5e-S#7i()kWd83sc(HQuLvcV0fp7tM%*l>xD4_z;Hr0`_f=oev@1{_kN?4QNBQtei@M!+RLw=H3_CbGL9Ec#|<s~{tN}{F2S4~BKTmg9S_=84D`bK$QOZqG;R!JFw%k1P}owGgjkOsSLR7ZJd`*74R3}nND@Rd^0tO%C~q`iz)GZt}3-S`vA_qC$QF{D8{dp}4V6{2>Ot-ja+&;y$oS>`9%F3(g@j)1n3qm^=&Un(bS*Y*G3Q{Dwx4xDMfG%RC+>W3l_1_UY=Dwa%?*W;vPNvQ~DUub9z=S?Iz%gxWgu1ggW{K+L~Zs_>Nx)6`)6kH$$`T0V8d7y(n7)tpsD^j^G!iB9x?gQr*mMI-rbkO@pIb$<x0Nof5bUtNskq3(t1swweJ`@vEL@0XkCC})LA@v)QI0DpJh$EMqW(07b+dcr4O5|L7MT1Z<>L5EX+<6;41InVI(Sld>7iCyJVl?7S7?{iG=Ri&~*6SF%Fd`#z9%ULiYJC0Jj=#gWa>Mc!5W#StvC`vK9#vW<OGiiriCTO=djt<A+>&fFK7!OO)9=B`S+c`MHNaTN9lVder-basp?JH14uBcmSa&+V$c%U&6t(%?f$&Qyo)P(n@^U7=CGm}q`pQ+B6l!7BJxP-~Y0@Tfc-wc_b~(`_qB9U6??5uw&8!*2yUQc)RceL;R<g20Rnm>m+JsZ%oC*XLo;;O2(tU*7fU!w5cK|XbJiyvzfy73k=mU=uzC=vPwTOp~2Epu%R}k>bg~<0U)Iir)(T}YFg+M=>0)gQtOQgDO`T92Ab{I6sTdD49Qj;Dqfvxrr?|D6mxg3uTEk6LrZDZ3TVui~$h`4gi1DOyMH)Kwb%ZdBz2l-4lyF^ZcRf{!>U_{sDfe^8AUey5xqu9^GAXy~--F2_SgD?p(Zy2oP26tGf4i^SshYzBb*ohqHixnyi2V8P1K_<mK<qV!BVwQFLms!1*^C!MC)3v=^pLk$Sa~RZF<g?_>nD3p5tK2r*4Ky2XjfLxEa-B+!##W1D0aG@AmVV@ZD<IzhxO&o+vqWOD^e#O#^Ts$)Nu>(tM8;8ESKr!O2hv4*;gLSXXw^h1aV)BIN!ACxmmuWBSmgsim&BDMoV5}VC}s*y>k|4aX>|tqjQpbt)udbigm>vEzj?#^0t~F+jz}g{l2g9gncEMJ7WW}g>x2Vcecc6LV2!v^3oneZrJs)X8+f@Pu`%bi2WMExuaNsP;8zld)^Ilpk<nH+A0p`*D!I&Y*V#`@+Vd>oVZ<G2=2Jb<&^E7+uI2j!<Z>RV8oa+x4iT-BQ_|1dI_u6`8p2Lha!&;GumVL%jc+$0#yV8oBz3uNENr4B#iB&bivzHKaEfj84>^2p^bHtrW9Uq;w1Bxg>Z#%={2>Xv8*uVadQ7KRwVv(V?dVx#kc)z%(Bb@y3Z(pUcrS40L(L8H?Kmos1GIa%;=q=GZb<o$BGVFEJ|vI#uAE7v3;kD?paI^yifdlN0NI!%T2;7@cJEq0hZuGoCC1^f_m0g*qA-vt9@p@A7Yhm7-S?$6Qa^vde`9qIhaQl_e9CYWz)B_^!=tWuo{Rm^1XJJ-L0ux!1Fkv<Pf2;Y`Xx`EiQLa5%o+21d6?1wIA+_82o2!yOm$esstx2btu~nEx16Yu$7N{A8qNYSkDMwT?j;H>fyj}MRN-Vp?u6}%V%RG$8Il}7<o=?7EL*bA<BS1vUhQF~onMhEE)|)pD=?^UtcC|?I26Oi01@BSQ=R3h^z|XfJnM1H^OWiigTZ=+YHS%nT^3kB;fv7q@FfqQK$Pl#=UO?Pg$JYZUJ3$*u%0#WB=q6u!PI6rO+25FLV{-GodF3q^s~*w)E`&kR-q1Dg6m@+&BjiU^^qXT6JLLhY7|di<th+a>2AhB4j{s+j=Tz#iPW}~C#<>e@uCwRV>|(}9(hLymq(nY=|8*nX<8pr;S|G|_%QrEw{X;a)H1D9KmU(cj$vTAif+KjB#V@armLxtUR8=kZ=)B=HeN&SOn)*+MDUgeq6N)OE-1_O&r8Om`w<ESMS3;ee5&N$BQ&H(hh`E@NKi5!8jOE!ja3J1KTZC@b7;kgekjo%^4-%Hw#`KxTKW4C<>B}-B7Z$T;7#J;w7Pl2(2^)>LQ^{BC(G(bQtNXRZNFVKS7xKt?F4UO(i6!=)i7x2w%MG>rjT&65ca+Vh-^^8iNO<j=)e4`N`v=W>=Xx3{|-RzeW>Vdev{mkwWnJLa+gLVbw}57RrV=&D2-x8?RP~=U+-MV0nO7#f9JtVZKtY7JTD@0_rKv#ffYdvi6R)rF(A2hYXKgtU*i)SR#9tecrD;0SKG3PfN9kI=!NHdC!joHRT42b{2Kt+D*+@J*2{>3G^~^R&pK`GNfsq~Uz9`6J5-T6b|dU9xv_<zuoir2-VI`V>6l(#@+dOD8^6iT()JiZtX}h!7J0Muu+{egRDSsF2b<XaZejz~*lZFlYc}<_lTa)?c3Js_`Bgl5qp@^m5R|5M)xTRT*9}hL_$ne>{&l0E0ij-a3oqiK$)UsGW*L`?<h<v#_!T!8+ixDUi$DKDFB^x1v5vocQk(gP>GePpr9PVB`JF5mR_Z^B=X3vEl4C%jgW7N0VOxvIe^|?*a-FQo^UcBzjaYv2>yS`wFBNQj`g9?4Tv-(JL$uYOyLKpL4fN;g9I7y7{b^N)PCQmC0KosM=sTJ_6u+yw@mP-}m~Vhm-faYZK22a}aGtkeV1$ScLs$KN#)S6Qv60HH?m)rfbBLk>;vu&!IE*(<3s+%=R(=l84khnczvKCIwWFQe{ZtwT=lAW!`#&p7=HtTBK>e=UL<gJz4$`?wnNsx{bptkW*w;&Fg76f8RS@qDH=AyTFG}o4S(2`Q7eF)((I_Q=jla7mim+zsC*(9>{oBk{!GGIdORS%r9*#w&^b>GJg#aPTobr71tu@{j#Mrv^c}YJFxnblwRc0J{gW+@S8eeV8F{R`atQ%ww7`o|)my!H_w9Wf#h5i#KM1|CBvP(dp{1<)Nt~DnyJ#65c(V1(zF=vy5-12iVcxU>wIOdDd$Kcvc;`f`0Jg?50`m_uT)BKwobggW7n;QN_!>9K*l&_};!Ub1zdBav#VE<<L2K-Y{g}-O{&tTnN&mMctb75LX{-yy<3+5pv*!_(_G<V<ecJQa;K=g{xZ#y02(v<nMG|GdanNLHbg5|}UU%bbiuIj2@d;@8c`3yX~?sDR~Ay|FDktl?{H1BTPT)(!u9V{J6eYp9}%x1N(P;tbaz^hpFKZP74{e)~D;L$8ur~afhJyJ(^>br)a_l*WNa>s=P={<t?8~=C!>%y>5zb|Aew=e!s@O@!;c3goy9><6u7!Ynk1mJ2u;ep)u&%%?pp@~M~g#?-SZwyqtA`>gYAC1XDKoq?pjgiy&J_L&9Ju*J2v3@>@1IXUIeFXLgm3UI4-WV2D%Nk%6q+owvo~;hEEdKMsR)fVojQmjsSM*OcN?vsWkHxONK}K^Od3S(Thz&iz2dZC{&};Qh7aE?}ny2?S6WG^ZM}Fu=58y(|RHMBQ+C7>5RGXcCo4m!ZBc>sc{~-ply%XlYFh_(j**74ARm%GxQ96*C;C)r}MxmOQ>dTbSd<4!zv#gRo{_^@TfS?n1sy=;V;@!p1N$~v#nEpxrM$>!-ND02DmN#qP_wjZpkdIE-ln+yymR$g*{-m}LOUbDI#3K=VW=NO%lhwg~k(-F`f20U05B9*g|A6$}$zEy3?X7D$kUO!Y`=L<@G*1|CaLDK*Ib(JCh+y_JM-WZbcY$JbZ_Xu}rSEv-n_&5e{6Ql=l)SHf6EqTi@y#0(r>5s$O}z*qOLD)u#Z<GcPox1P0L!nxrq>1RdJUBHeUBH5FJ39-N5Hzt2~=>({1cT$AshhE^TA9O+b!g6D{laStw!(7!5{r2c>nnmfDe`6%=yzR50&r(=!9$h_7-#j(axXnc<6W#L7e_Dh6Q{F*|+bRGk!!>U>4S0f^__e#7ozXfI>0hNPUDnc=Vk{Pk4wv;bFP$CmuV^H00!!w;rDzscHU;(6?&<rt;I`mwsc$P<=X1kcR!KKAmS7Je(gd{c;$*j+DN_+x(klLSpx)nM}p%#cVNt{aK~ppAy|JarD{q)ZOfh;{AD!@GdzS;8L^<82fKG6EwWTR{p0cUXKh3k^M~UkRsZ#U5`lhw%A)KAd0RNYVbvTbg<1$h!JmZKe~n-;bSX_54{a})?Ywdku;oYR$pK48y~N`P5uruerK%aB@Xx;f3l;OE?8##$&g-3u{E06dnM^mmcCz^Sia8%IrA^Lee&v+H(f%Jk(l&K5N}k-pEGLp5uLV^+#`-Y-TiK=Z5x8|C+fpt?qqfC+{ylZy$zRtQ2Rprw_w*ub@p^Dbo`kiNH9NvY%|Wj2bG`*si*tQSVh$kIozi?(9&M3@)19utXI~jqn?m|4&mptR4^hhWvut+o@RO(wruxb()qN3p$fCFKX~>31C*}?ng")).decode("utf-8").split("\n")
_TC={(_TC_S[i],_TC_S[i+1]):(0.0 if _TC_S[i+2]=="0" else (0.5 if _TC_S[i+2]=="h" else 2.0)) for i in range(0,len(_TC_S),3)}
def _d(s):return int(s,36)
_PK={k:(v[0],v[1],_d(v[2:4]),_d(v[4:6]),_d(v[6:8]),_d(v[8:10]),_d(v[10:12]),_d(v[12:14]),_d(v[14]),tuple(_d(v[i:i+2]) for i in range(15,len(v),2))) for k,v in (x.split(":") for x in _PK_S.split(";"))}
_MVS=[]
_MV={}
for _x in _MV_S.split(";"):
 _k,_v=_x.split(":");_ac=_d(_v[4:6])
 _row=(_k,_v[0],int(_v[1]),_d(_v[2:4]),None if _ac==999 else _ac,_d(_v[6])-10,_d(_v[7:9])-100,_d(_v[9]),_d(_v[10]),_d(_v[11]),_d(_v[12:14]))
 _MVS.append(_row);_MV[_k]=_row
_CR=(0.0625,0.125,0.25,1.0/3.0,0.5)
_FX={"sonic-boom":20,"dragon-rage":40,"seismic-toss":50,"night-shade":50}
_OH={"guillotine","horn-drill","fissure","sheer-cold"}
_MH=((2,0.375),(3,0.375),(4,0.125),(5,0.125))
_RC={};_SC={};_PC={}
def _sm(s):s=max(-6,min(6,int(s)));return (2+s)/2.0 if s>=0 else 2.0/(2-s)
def _am(s):s=max(-6,min(6,int(s)));return (3+s)/3.0 if s>=0 else 3.0/(3-s)
def _ef(mt,a,b):
 m=_TC.get((mt,a),1.0)
 if b!="_":m*=_TC.get((mt,b),1.0)
 return m
def _sp(sp,st=None,su=None):
 r=_PK.get(sp);b=r[7] if r else 100;g=(st or {}).get("speed",(st or {}).get("spe",0))
 e=math.floor(b*_sm(g))
 if su=="paralysis":e=math.floor(e*0.25)
 return max(1,e)
def _tp(sa,pa,sb,pb):
 if pa>pb:return 1.0,0.0
 if pb>pa:return 0.0,1.0
 if sa>sb:return 1.0,0.0
 if sb>sa:return 0.0,1.0
 return 0.5,0.5
def _rl(asp,mid,dsp,ast=None,dst=None,brn=False,crt=False):
 m=_MV.get(mid);ap=_PK.get(asp);dp=_PK.get(dsp)
 if not m or not ap or not dp:return (0,)*16
 c=m[2];ast=ast or {};dst=dst or {}
 sa=ast.get("attack",ast.get("atk",0)) if c==0 else ast.get("sp_atk",ast.get("spa",0))
 sd=dst.get("defense",dst.get("def",0)) if c==0 else dst.get("sp_def",dst.get("spd",0))
 if crt:
  if sa<0:sa=0
  if sd>0:sd=0
 k=(asp,mid,dsp,sa,sd,bool(brn),bool(crt))
 r=_RC.get(k)
 if r is not None:return r
 ef=_ef(m[1],dp[0],dp[1])
 if ef<=0.0:r=(0,)*16;_RC[k]=r;return r
 if mid in _FX:r=(_FX[mid],)*16;_RC[k]=r;return r
 if mid in _OH:r=(dp[2],)*16;_RC[k]=r;return r
 pw=m[3]
 if pw<=0:r=(0,)*16;_RC[k]=r;return r
 a=math.floor((ap[3] if c==0 else ap[5])*_sm(sa))
 d=max(1,math.floor((dp[4] if c==0 else dp[6])*_sm(sd)))
 s1=math.floor(math.floor(22*pw*a/d)/50)
 if brn and c==0:s1=math.floor(s1*0.5)
 s3=s1+2
 if crt:s3=math.floor(s3*2.0)
 sb=1.5 if m[1] in (ap[0],ap[1]) else 1.0
 r=tuple(math.floor((math.floor(math.floor(s3*x/100)*sb) if sb!=1.0 else math.floor(s3*x/100))*ef) for x in range(85,101))
 _RC[k]=r;return r
def _ea(mid,ast=None,dst=None):
 if mid in _OH:return 0.30
 m=_MV.get(mid)
 if not m or m[4] is None:return 1.0
 g=((ast or {}).get("accuracy",(ast or {}).get("acc",0)))-((dst or {}).get("evasion",(dst or {}).get("eva",0)))
 return max(0.0,min(1.0,math.floor(m[4]*_am(g))/100.0))
def _mm(asp,mid,dsp,dhp,ohp,ast=None,dst=None,brn=False):
 m=_MV.get(mid)
 if not m:return (0.0,0.0,0.0,0.0,0.0,0.0,1.0,0)
 ea=_ea(mid,ast,dst);pri=m[5]
 if mid in _FX or mid in _OH:
  dv=float(_rl(asp,mid,dsp,ast,dst,brn,False)[0])
  return (dv*ea,min(dv,float(dhp))*ea,ea if dv>=dhp else 0.0,1.0 if (ea>=0.999 and dv>=dhp and dv>0) else 0.0,0.0,0.0,ea,pri)
 dp=_PK.get(dsp);ef=_ef(m[1],dp[0],dp[1]) if dp else 0.0
 if ef<=0.0 or m[3]<=0:return (0.0,0.0,0.0,0.0,0.0,0.0,ea,pri)
 c=m[2];ast=ast or {};dst=dst or {}
 sk=ast.get("attack",ast.get("atk",0)) if c==0 else ast.get("sp_atk",ast.get("spa",0))
 dk=dst.get("defense",dst.get("def",0)) if c==0 else dst.get("sp_def",dst.get("spd",0))
 k=(asp,mid,dsp,sk,dk,bool(brn))
 cs=_SC.get(k);rn=_rl(asp,mid,dsp,ast,dst,brn,False);rc=_rl(asp,mid,dsp,ast,dst,brn,True)
 if cs is not None:mn,mc,pc,eh=cs
 else:
  pc=_CR[min(4,max(0,m[7]))];mn=sum(rn)/16.0;mc=sum(rc)/16.0
  eh=float(m[8]) if (m[9]<=1 or m[8]==m[9]) else 3.0
  _SC[k]=(mn,mc,pc,eh)
 avh=(1.0-pc)*mn+pc*mc;hd=((m[8],1.0),) if (m[9]>1 and m[8]==m[9]) else (_MH if m[9]>1 else ((1,1.0),))
 ed=ea*eh*avh;kh=0.0;ch=0.0
 for hc,hp in hd:
  if hc==1:
   kh+=hp*((1.0-pc)*(sum(1 for x in rn if x>=dhp)/16.0)+pc*(sum(1 for x in rc if x>=dhp)/16.0))
   ch+=hp*((1.0-pc)*(sum(min(x,dhp) for x in rn)/16.0)+pc*(sum(min(x,dhp) for x in rc)/16.0))
  else:
   ch+=hp*min(float(dhp),hc*avh)
   if hc*rn[0]>=dhp:kh+=hp
   elif hc*rc[-1]>=dhp:
    ld=hc*rn[0];hd2=hc*rn[-1];fn=1.0 if ld>=dhp else (0.0 if hd2<dhp else (hd2-dhp)/max(1.0,hd2-ld))
    lc=hc*rc[0];hc2=hc*rc[-1];fc=1.0 if lc>=dhp else (0.0 if hc2<dhp else (hc2-dhp)/max(1.0,hc2-lc))
    kh+=hp*((1.0-pc)*fn+pc*fc)
 kp=ea*kh;ec=ea*ch;sko=1.0 if (ea>=0.999 and rn[0]*m[8]>=dhp) else 0.0
 dr=m[6];hl=max(0.0,math.floor(ec*dr/100.0)) if (dr>0 and ec>0) else 0.0
 rl=min(float(ohp),max(1.0,math.floor(ec*abs(dr)/100.0))*ea) if (dr<0 and ec>0) else 0.0
 return (ed,ec,kp,sko,hl,rl,ea,pri)
def _ms(sp,mid):
 pk=_PK.get(sp);m=_MV.get(mid)
 if not pk or not m or m[3]<=0:return 0.0
 ak=pk[3] if m[2]==0 else pk[5];sf=(ak/max(pk[3],pk[5],1))**1.6
 st=1.5 if m[1] in (pk[0],pk[1]) else 1.0;ac=(m[4] if m[4] is not None else 100)/100.0
 ep=40.0 if mid in _FX else m[3]*(3.0 if m[9]>1 and m[8]!=m[9] else float(m[8]))
 pb=1.0+0.12*max(0,m[5]);db=1.0+(0.08 if m[6]>0 else (-0.06 if m[6]<0 else 0.0))
 ppf=1.0 if m[10]>=10 else (0.94 if m[10]>=5 else 0.85)
 return (ep*ac*st*sf*pb*db*ppf)/100.0
def _gp(sp):
 pr=_PC.get(sp)
 if pr is not None:return pr
 r=_PK.get(sp)
 if r and r[9]:pl=[_MVS[i][0] for i in r[9]]
 elif r:
  pl=[mid for _,mid in sorted(((_ms(sp,row[0]),row[0]) for row in _MVS if row[3]>0),reverse=True)[:12]]
 else:pl=[]
 sc={mid:_ms(sp,mid) for mid in pl}
 hy=[];sn=set()
 def _ad(ms,w):
  if len(ms)<4:return
  fs=frozenset(ms[:4])
  if fs not in sn:sn.add(fs);hy.append((fs,w))
 if len(pl)>=4:
  ch=[];ut=set();rm=list(pl)
  while rm and len(ch)<4:
   bm=max(rm,key=lambda x:sc[x]+(0.35 if _MV[x][1] not in ut else 0.0))
   rm.remove(bm);ch.append(bm);ut.add(_MV[bm][1])
  _ad(ch,2.2);_ad(pl[:4],1.8)
  _ad(sorted(pl,key=lambda x:(sc[x]*(1.15 if (_MV[x][4] or 100)>=95 else 0.65),x),reverse=True)[:4],1.5)
  _ad(sorted(pl,key=lambda x:((_MV[x][3] or 0)*(1.5 if _MV[x][1] in (r[0],r[1]) else 1.0),sc[x]),reverse=True)[:4],1.4)
  for di in range(min(4,len(ch))):
   for al in pl[4:min(len(pl),10)]:
    if al not in ch:a2=list(ch);a2[di]=al;_ad(a2,0.75*(sc[al]/max(0.1,sc[ch[di]])))
    if len(hy)>=12:break
   if len(hy)>=12:break
 tw=sum(w for _,w in hy) or 1.0
 pr=(pl,sc,[(fs,w/tw) for fs,w in hy]);_PC[sp]=pr;return pr
def _ip(sp,kn):
 pl,sc,hy=_gp(sp);rs={str(m).strip().lower() for m in (kn or []) if m}
 if len(rs)>=4:return {m:1.0 for m in rs}
 mt=[(fs,w) for fs,w in hy if rs.issubset(fs)]
 if mt:
  tot=sum(w for _,w in mt) or 1.0;ps={}
  for fs,w in mt:
   nw=w/tot
   for mid in fs:ps[mid]=ps.get(mid,0.0)+nw
  for m in rs:ps[m]=1.0
  return ps
 ps={m:1.0 for m in rs};rem=max(0,4-len(rs))
 if rem>0:
  un=[(mid,sc.get(mid,0.1)) for mid in pl if mid not in rs];ts=sum(s for _,s in un) or 1.0
  for mid,s in un:ps[mid]=min(1.0,rem*(s/ts))
 return ps
def _adist(osp,kn,ost,osu,tsp,thp,tst):
 ip=_ip(osp,kn)
 if not ip:return [],(0.0,0.0,0.0,0.0,0.0)
 hp=max(1,int(thp));oslo=_sp(osp,ost,osu)<_sp(tsp,tst,None);es=[];am=P["agg_mix"]
 for mid,pi in ip.items():
  mt=_mm(osp,mid,tsp,hp,100,ost,tst,osu=="burn")
  ef=min(1.0,mt[1]/hp);kp=mt[2];pri=mt[7];ac=mt[6]
  ua=ef+0.55*kp+(0.25 if (oslo and pri>0 and kp>0.3) else 0.0)
  us=ef*(1.0 if ac>=0.90 else 0.80)+0.35*mt[3]-0.08*(mt[5]/100.0)
  es.append([mid,pi,ef,kp,ua,us,mt,0.0])
 ma=max(e[4] for e in es);ms=max(e[5] for e in es)
 wa=[e[1]*math.exp((e[4]-ma)/0.18) for e in es];ws=[e[1]*math.exp((e[5]-ms)/0.18) for e in es]
 sa=sum(wa) or 1.0;ss=sum(ws) or 1.0
 for e,a,s in zip(es,wa,ws):e[7]=am*(a/sa)+(1.0-am)*(s/ss)
 es.sort(key=lambda e:(-e[7],e[0]))
 mtv=sum(e[7]*e[2] for e in es);vr=sum(e[7]*((e[2]-mtv)**2) for e in es)
 ra=min(1.5,mtv+0.65*math.sqrt(max(0.0,vr)));wt=max((e[2] for e in es),default=0.0)
 ek=sum(e[7]*e[3] for e in es);q85=wt;cum=0.0
 for e in sorted(es,key=lambda e:e[2]):
  cum+=e[7]
  if cum>=0.85:q85=e[2];break
 return es,(mtv,ra,q85,wt,ek)
def _ohp(o):r=_PK.get(str(o.get("species","")).strip().lower());m=r[2] if r else 150;return max(1,round(m*float(o.get("hp_percent",100.0))/100.0))
def _mhp(m):
 r=_PK.get(str(m.get("species","")).strip().lower());mh=int(m.get("max_hp") or (r[2] if r else 100))
 ch=int(m.get("current_hp") if m.get("current_hp") is not None else round(mh*float(m.get("hp_percent",100.0))/100.0))
 return max(0,ch),max(1,mh)
def _sv(m):r=_PK.get(str(m.get("species","")).strip().lower());c=r[8] if r else 5;ch,mh=_mhp(m);return (0.35+0.65*(c/14.0))*(ch/mh)
def _tv(sm):md=P["threat_mode"];return sm[0] if md=="mean" else (sm[2] if md=="upper_q85" else (sm[3] if md=="worst_case" else sm[1]))
def _smv(mon,opp,oe,os,orm):
 sp=str(mon.get("species","")).strip().lower();tsp=str(opp.get("species","")).strip().lower()
 ohp,omx=_mhp(mon);php=_ohp(opp);ost=mon.get("stat_stages") or {};pst=opp.get("stat_stages") or {}
 osp=_sp(sp,ost,mon.get("status"));psp=_sp(tsp,pst,opp.get("status"));oed=_tv(os);okp=os[4];out=[]
 for idx,mv in enumerate(mon.get("moves") or []):
  pp=int(mv.get("pp") if mv.get("pp") is not None else 1)
  if pp<=0:continue
  mid=str(mv.get("identifier","")).strip().lower();mt=_mm(sp,mid,tsp,php,max(1,ohp),ost,pst,mon.get("status")=="burn")
  pri=mt[7];pf=sum(e[7]*_tp(osp,pri,psp,e[6][7])[0] for e in oe) if oe else _tp(osp,pri,psp,0)[0]
  pex=pf+(1.0-pf)*(1.0-okp);df=mt[1]/max(1,php);kp=mt[2]
  sc=(P["opp_hp_weight"]*df*pex+P["ko_opp_reward"]*kp*pex+(pf*kp)*oed*P["own_hp_weight"]
      +P["priority_weight"]*max(0,pri)*(0.25 if osp>psp else 1.0)
      +P["drain_weight"]*(mt[4]/max(1,omx))*pex-P["recoil_weight"]*(mt[5]/max(1,omx))*pex)
  if mt[3]>=1.0 and pf>=0.999:sc+=1.25
  elif mt[3]>=1.0:sc+=0.55
  if pp<=2 and mt[3]<1.0:sc-=P["pp_low_penalty"]
  if orm<=1 and df>0:sc+=P["endgame_weight"]*min(1.0,df)
  out.append((sc,-idx,idx,pf,mt[3]))
 out.sort(reverse=True);return out
def _esw(mon,opp,orm,frc,obs):
 sp=str(mon.get("species","")).strip().lower();ch,mh=_mhp(mon)
 if ch<=0 or mon.get("fainted"):return -9999.0
 osp=str(opp.get("species","")).strip().lower()
 oe,os=_adist(osp,opp.get("known_moves") or [],opp.get("stat_stages"),opp.get("status"),sp,ch,mon.get("stat_stages"))
 et=_tv(os);ek=os[4]
 if not frc:
  shp=max(0,round(ch*max(0.0,1.0-et)))
  if shp<=0 or ek>=0.70:return -5.0-ek
  sm=dict(mon,current_hp=shp)
 else:sm=mon
 ms=_smv(sm,opp,oe,os,orm);bo=ms[0][0] if ms else 0.0;hf=_mhp(sm)[0]/mh;ov=_sv(mon)
 osp2=_sp(osp,opp.get("stat_stages"),opp.get("status"));msp=_sp(sp,mon.get("stat_stages"),mon.get("status"))
 tmp=P["tempo_weight"] if msp>osp2 else (-0.5*P["tempo_weight"] if msp<osp2 else 0.0)
 pp=P["counter_preserve_weight"]*ov*et if (orm>=3 and et>0.45) else 0.0;cp=0.0
 if not frc:
  hist=obs.get("battle_history") or [];trn=int(obs.get("turn",1))
  rec=[e for e in hist[-18:] if e.get("type")=="switch" and e.get("side")=="a" and (trn-int(e.get("turn",0)))<=3] if hist and trn>1 else []
  cp=P["switch_hysteresis"] if any(str(e.get("pokemon","")).lower()==sp for e in rec) else (P["switch_hysteresis"]*0.6 if len(rec)>=2 else 0.0)
 return (1.0 if frc else 0.55)*bo+P["own_hp_weight"]*hf-(0.85 if frc else 1.25)*et-P["ko_own_penalty"]*ek*(0.6 if frc else 1.3)+tmp-pp-cp
def _fsw(sws,bnc,opp,orm,obs):
 bi={b.get("index"):b for b in bnc};ba=sws[0];bs=-1e9
 for a in sws:
  m=bi.get(a.get("index"))
  if not m or m.get("fainted"):continue
  s=_esw(m,opp,orm,True,obs)
  if s>bs or (s==bs and a["index"]<ba["index"]):bs=s;ba=a
 return ba
def _inner(obs):
 lg=obs.get("legal_actions") or []
 if not lg:return {"action":"struggle"}
 ms=[a for a in lg if a.get("action")=="move"];sws=[a for a in lg if a.get("action")=="switch"]
 own=obs.get("active_pokemon") or {};opp=obs.get("opponent_active") or {};bnc=obs.get("bench") or []
 orm=int(obs.get("opponent_remaining_count",6))
 if not ms:return _fsw(sws,bnc,opp,orm,obs) if sws else {"action":"struggle"}
 if any(a.get("action")=="struggle" for a in lg):return {"action":"struggle"}
 osp=str(own.get("species","")).strip().lower();ohp,omx=_mhp(own)
 oe,os=_adist(str(opp.get("species","")).strip().lower(),opp.get("known_moves") or [],opp.get("stat_stages"),opp.get("status"),osp,max(1,ohp),own.get("stat_stages"))
 sc=_smv(own,opp,oe,os,orm);li={a["index"] for a in ms};lsc=[r for r in sc if r[2] in li]
 if not lsc:return ms[0]
 tm=lsc[0];ba={"action":"move","index":tm[2]}
 if POLICY=="P2" or not sws or (tm[4]>=1.0 and tm[3]>=0.999):return ba
 ts=_tv(os);ks=os[4];ov=_sv(own)
 sv=tm[0]+P["own_hp_weight"]*(ohp/omx)-P["own_hp_weight"]*ts*(0.6+0.8*ov)-P["ko_own_penalty"]*ks*ov
 rpk=_PK.get(osp)
 if (rpk[8] if rpk else 5)<=3 and ks>0.5:sv+=P["sacrifice_bonus"]
 bi={b.get("index"):b for b in bnc};bsa=None;bsv=-1e9
 for a in sws:
  m=bi.get(a.get("index"))
  if not m or m.get("fainted"):continue
  adj=_esw(m,opp,orm,False,obs)-P["switch_cost"]
  if adj>bsv or (adj==bsv and a["index"]<bsa["index"]):bsv=adj;bsa=a
 if bsa is not None and bsv>sv+P["switch_gain_margin"] and ts>0.30:return bsa
 return ba
def choose_move(state: dict) -> dict:
 lg=state.get("legal_actions") or []
 try:
  act=_inner(state)
  return act if act in lg else (lg[0] if lg else {"action":"struggle"})
 except Exception:
  return lg[0] if lg else {"action":"struggle"}
