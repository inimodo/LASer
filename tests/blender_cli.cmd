@rem CI only. Execute the background export script in the separate Blender Python wheel.
@"%LASER_BPY%" -c "import runpy,sys; runpy.run_path(sys.argv[sys.argv.index('--python')+1],run_name='__main__')" %*
