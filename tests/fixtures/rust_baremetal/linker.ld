MEMORY
{
  FLASH (rx) : ORIGIN = 0x20000000, LENGTH = 512K
  RAM (rwx)  : ORIGIN = 0x80000000, LENGTH = 128K
}

ENTRY(_start)
EXTERN(Default_Handler)

SECTIONS
{
  .init : ALIGN(8)
  {
    KEEP(*(.init .init.*))
  } > FLASH

  .trap : ALIGN(4)
  {
    KEEP(*(.trap .trap.*))
  } > FLASH

  .text : ALIGN(4)
  {
    *(.text .text.*)
  } > FLASH

  .rodata : ALIGN(8)
  {
    *(.rodata .rodata.*)
  } > FLASH

  .data : ALIGN(8)
  {
    _sdata = .;
    *(.data .data.*)
    *(.sdata .sdata.*)
    _edata = .;
  } > RAM AT > FLASH
  _sidata = LOADADDR(.data);

  .bss (NOLOAD) : ALIGN(8)
  {
    _sbss = .;
    *(.bss .bss.*)
    *(.sbss .sbss.*)
    *(COMMON)
    _ebss = .;
  } > RAM

  _stack_top = ORIGIN(RAM) + LENGTH(RAM);

  /DISCARD/ :
  {
    *(.eh_frame)
    *(.eh_frame_hdr)
  }
}
